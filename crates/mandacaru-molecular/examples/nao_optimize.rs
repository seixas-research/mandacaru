//! Automated multi-environment variational optimizer for Mandacaru's compact `NAO` basis
//! recipe table (`crates/mandacaru-basis/data/nao_recipes.json`, elements `Z = 1..=86`, H to Rn).
//!
//! For every element `Z`:
//! 1. Calibrates compact solid-state-friendly per-valence-channel cutoff radii `shell_cutoffs_bohr`.
//! 2. Builds a multi-geometry molecular + heteronuclear training set:
//!    - Homonuclear dimer `X2` at compressed (`0.92 R0`) and equilibrium (`1.05 R0`) bond lengths.
//!    - Heteronuclear oxide `XO` (for metals / d-block / f-block) or hydride `XH` (for nonmetals).
//! 3. Optimizes Tier 1 (`DZP`-class: 2nd zetas + polarization shells, testing both optimized
//!    hydrogenic and core-projected perturbative polarization) and Tier 2 (`TZ2P`-class:
//!    contracted 3rd zetas + 2nd polarization) by coordinate-descent golden-section minimization
//!    of the multi-geometry RMS energy error vs. converged `TZ2P` (with scalar ZORA for `Z >= 37`).
//!
//! Usage:
//!   cargo run --release -p mandacaru-molecular --example nao_optimize -- \
//!     --start 1 --end 86 --jobs 4 --out crates/mandacaru-basis/data/nao_recipes.json

use mandacaru_basis::{
    nao::{reference_shell_info, AUTO_RELATIVITY_MIN_Z},
    nao_recipes::{ElementRecipe, ExtraOrbitalRecipe, NaoTier, RecipeDatabase, RecipeMetrics},
};
use mandacaru_math::{units::HARTREE_TO_EV, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_models::relativity::Treatment;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};

/// Element symbols and empirical single-bond covalent / probe radii in Angstrom (`Z = 1..=86`,
/// Pyykko 2009; compressed probe radii for noble gases to exercise valence/polarization overlap).
const ELEMENTS_1_86: [(&str, f64); 86] = [
    ("H", 0.37),
    ("He", 0.90),
    ("Li", 1.33),
    ("Be", 1.02),
    ("B", 0.85),
    ("C", 0.75),
    ("N", 0.71),
    ("O", 0.63),
    ("F", 0.64),
    ("Ne", 1.05),
    ("Na", 1.55),
    ("Mg", 1.39),
    ("Al", 1.26),
    ("Si", 1.16),
    ("P", 1.11),
    ("S", 1.03),
    ("Cl", 0.99),
    ("Ar", 1.35),
    ("K", 1.96),
    ("Ca", 1.71),
    ("Sc", 1.48),
    ("Ti", 1.36),
    ("V", 1.34),
    ("Cr", 1.22),
    ("Mn", 1.19),
    ("Fe", 1.16),
    ("Co", 1.11),
    ("Ni", 1.10),
    ("Cu", 1.12),
    ("Zn", 1.18),
    ("Ga", 1.24),
    ("Ge", 1.21),
    ("As", 1.21),
    ("Se", 1.16),
    ("Br", 1.14),
    ("Kr", 1.50),
    ("Rb", 2.10),
    ("Sr", 1.85),
    ("Y", 1.63),
    ("Zr", 1.54),
    ("Nb", 1.47),
    ("Mo", 1.38),
    ("Tc", 1.28),
    ("Ru", 1.25),
    ("Rh", 1.25),
    ("Pd", 1.20),
    ("Ag", 1.28),
    ("Cd", 1.36),
    ("In", 1.42),
    ("Sn", 1.40),
    ("Sb", 1.40),
    ("Te", 1.36),
    ("I", 1.33),
    ("Xe", 1.65),
    ("Cs", 2.32),
    ("Ba", 1.96),
    ("La", 1.80),
    ("Ce", 1.63),
    ("Pr", 1.76),
    ("Nd", 1.74),
    ("Pm", 1.73),
    ("Sm", 1.72),
    ("Eu", 1.68),
    ("Gd", 1.69),
    ("Tb", 1.68),
    ("Dy", 1.67),
    ("Ho", 1.66),
    ("Er", 1.65),
    ("Tm", 1.64),
    ("Yb", 1.70),
    ("Lu", 1.62),
    ("Hf", 1.52),
    ("Ta", 1.46),
    ("W", 1.37),
    ("Re", 1.31),
    ("Os", 1.29),
    ("Ir", 1.22),
    ("Pt", 1.23),
    ("Au", 1.24),
    ("Hg", 1.33),
    ("Tl", 1.44),
    ("Pb", 1.44),
    ("Bi", 1.51),
    ("Po", 1.45),
    ("At", 1.47),
    ("Rn", 1.75),
];

fn is_noble_gas(z: u8) -> bool {
    matches!(z, 2 | 10 | 18 | 36 | 54 | 86)
}

fn is_nonmetal_hydride_partner(z: u8) -> bool {
    matches!(
        z,
        5 | 6 | 7 | 8 | 9 | 14 | 15 | 16 | 17 | 32 | 33 | 34 | 35 | 52 | 53 | 85
    )
}

#[derive(Clone)]
struct TrainingGeom {
    numbers: Vec<u8>,
    positions_bohr: Vec<[f64; 3]>,
    particles: [usize; 2],
    unrestricted: bool,
    partner: Option<(u8, ElementRecipe)>,
}

fn dummy_grid() -> SpatialGrid {
    SpatialGrid::new(
        [4, 4, 4],
        [0.0; 3],
        [5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
        false,
    )
    .unwrap()
}

fn base_nao_json(
    nz: u8,
    np: u8,
    relativity: &str,
    points: usize,
    energy_shift: Option<f64>,
) -> Value {
    json!({
        "name": "NAO",
        "n_zeta": nz,
        "n_polarization": np,
        "diffuse": 0,
        "onset": 5.669_178_25,
        "width": 1.889_726_08,
        "wall_radius": 7.558_904_33,
        "scale": 1.0,
        "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4,
        "points": points,
        "r_max": 25.0,
        "integration_level": 0,
        "relativity": relativity,
        "reference_functional": "pbe",
        "energy_shift": energy_shift,
    })
}

fn spec_for_geom(
    z: u8,
    target_spec: &Value,
    partner: Option<&(u8, ElementRecipe)>,
    relativity: &str,
    points: usize,
    partner_tier: NaoTier,
) -> String {
    if let Some((zp, rec_p)) = partner {
        let mut p_spec = base_nao_json(2, 1, relativity, points, Some(0.01));
        p_spec["tier"] = json!(partner_tier.name());
        p_spec["recipe_override"] = rec_p.to_value();
        let mut map = serde_json::Map::new();
        map.insert(z.to_string(), target_spec.clone());
        map.insert(zp.to_string(), p_spec);
        json!({
            "name": "per_element",
            "elements": Value::Object(map),
        })
        .to_string()
    } else {
        target_spec.to_string()
    }
}

fn eval_geom_energy_ev(
    ctx: &Context,
    z: u8,
    g: &TrainingGeom,
    target_spec: &Value,
    relativity: &str,
    points: usize,
    partner_tier: NaoTier,
) -> Result<f64, String> {
    let cell = [[25.0, 0.0, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 25.0]];
    let geom = Geometry::new(
        g.numbers.clone(),
        g.positions_bohr.clone(),
        cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .map_err(|e| format!("geom: {e}"))?;
    let spec_str = spec_for_geom(
        z,
        target_spec,
        g.partner.as_ref(),
        relativity,
        points,
        partner_tier,
    );
    let ints = MolecularIntegrals::new(ctx, geom, dummy_grid(), &spec_str, "spectral", None)
        .map_err(|e| format!("integrals: {e}"))?;
    let scf_opts = ScfOptions {
        max_iterations: 90,
        tolerance: 2e-5,
        diis: true,
        guesses: 2,
        symmetrize: false,
    };
    let smearing = if (21..=30).contains(&z) || (39..=48).contains(&z) || (57..=80).contains(&z) {
        0.008
    } else {
        0.003
    };
    let st = ints
        .kohn_sham_smeared(
            "pbe",
            g.particles,
            g.unrestricted,
            &scf_opts,
            "fermi-dirac",
            smearing,
        )
        .map_err(|e| format!("scf: {e}"))?;
    if !st.converged {
        return Err("SCF did not converge".to_string());
    }
    Ok((st.electronic_energy + ints.nuclear) * HARTREE_TO_EV)
}

/// Multi-geometry mean variational energy difference (meV/atom) of `recipe` at `tier` relative
/// to the heuristic `TZ2P` reference `ref_energies_ev` (lower / more negative = closer to CBS).
fn eval_recipe_err_mev(
    ctx: &Context,
    z: u8,
    geoms: &[TrainingGeom],
    ref_energies_ev: &[f64],
    recipe: &ElementRecipe,
    tier: NaoTier,
    relativity: &str,
    points: usize,
) -> f64 {
    let (nz, np) = if tier == NaoTier::Accurate {
        (3, 2)
    } else {
        (2, 1)
    };
    let mut spec = base_nao_json(nz, np, relativity, points, Some(0.01));
    spec["tier"] = json!(tier.name());
    spec["recipe_override"] = recipe.to_value();

    let mut sum = 0.0_f64;
    for (g, &e_ref) in geoms.iter().zip(ref_energies_ev) {
        match eval_geom_energy_ev(ctx, z, g, &spec, relativity, points, tier) {
            Ok(e) => {
                sum += 1000.0 * (e - e_ref) / (g.numbers.len() as f64);
            }
            Err(_) => return 1e9,
        }
    }
    sum / (geoms.len() as f64)
}

/// 1D quadratic-interpolation line search minimizing `f(x)` on `[lo, hi]` given `f(1.0) = f_mid`,
/// using only 3 new function evaluations (`x_lo`, `x_hi`, and the fitted parabola vertex).
fn quad_minimize_1d(lo: f64, hi: f64, f_mid: f64, mut f: impl FnMut(f64) -> f64) -> (f64, f64) {
    let x1 = 0.72_f64.max(lo);
    let x2 = 1.0_f64;
    let x3 = 1.38_f64.min(hi);
    let y1 = f(x1);
    let y2 = f_mid;
    let y3 = f(x3);

    let (mut best_x, mut best_f) = (x2, y2);
    if y1 < best_f {
        best_x = x1;
        best_f = y1;
    }
    if y3 < best_f {
        best_x = x3;
        best_f = y3;
    }

    // Fit Lagrange quadratic through (x1, y1), (x2, y2), (x3, y3).
    let d12 = x1 - x2;
    let d13 = x1 - x3;
    let d23 = x2 - x3;
    let a = y1 / (d12 * d13) - y2 / (d12 * d23) + y3 / (d13 * d23);
    let b = -(y1 * (x2 + x3) / (d12 * d13) - y2 * (x1 + x3) / (d12 * d23)
        + y3 * (x1 + x2) / (d13 * d23));
    let x_probe = if a > 1e-6 && y1 < 1e8 && y2 < 1e8 && y3 < 1e8 {
        let vertex = (-b / (2.0 * a)).clamp(lo, hi);
        if (vertex - x1).abs() < 0.03 || (vertex - x2).abs() < 0.03 || (vertex - x3).abs() < 0.03 {
            if y1 < y3 {
                0.5 * (lo + x1)
            } else {
                0.5 * (x3 + hi)
            }
        } else {
            vertex
        }
    } else if y1 < y3 {
        lo
    } else {
        hi
    };
    let y_probe = f(x_probe);
    if y_probe < best_f {
        best_x = x_probe;
        best_f = y_probe;
    }
    (best_x, best_f)
}

fn hydrogenic_z(n: usize, l: usize, radius: f64) -> f64 {
    (3.0 * (n * n) as f64 - (l * (l + 1)) as f64) / (2.0 * radius.max(0.15))
}

fn optimize_element(
    z: u8,
    h_recipe: Option<&ElementRecipe>,
    o_recipe: Option<&ElementRecipe>,
) -> Result<ElementRecipe, String> {
    let t0 = Instant::now();
    let (symbol, r_cov_ang) = ELEMENTS_1_86[(z - 1) as usize];
    let r_cov_bohr = LengthUnit::Angstrom.to_bohr(r_cov_ang);
    let rel_treat = if z >= AUTO_RELATIVITY_MIN_Z {
        Treatment::Scalar
    } else {
        Treatment::None
    };
    let rel_str = if rel_treat == Treatment::Scalar {
        "scalar"
    } else {
        "none"
    };
    let points = 1600usize;
    let ctx = Context::new(Some(1), 2 << 30).map_err(|e| format!("ctx: {e}"))?;

    let info = reference_shell_info(&ctx, z, "pbe", rel_treat, 0.01)
        .map_err(|e| format!("ref_shell_info(Z={z}): {e}"))?;

    // Calibrate solid-state-friendly per-shell valence cutoffs: preserve exact `0.01 eV`
    // energy_shift cutoffs for compact/medium shells while capping overly diffuse free-atom
    // alkali/metal/lanthanide tails that slow down bulk crystal calculations.
    let mut shell_cutoffs = BTreeMap::new();
    for (&l, &rc_raw) in &info.baseline_cutoffs {
        let cap = match l {
            0 => 12.5,
            1 => 11.0,
            2 => 8.5,
            _ => 7.0,
        };
        let rc = rc_raw.min(cap).max(4.5);
        shell_cutoffs.insert(l, (rc * 100.0).round() / 100.0);
    }
    let max_val_rc = shell_cutoffs.values().copied().fold(6.0_f64, f64::max);

    // Build multi-environment training geometries:
    //   - Homonuclear bonding dimer X2 (`0.96 R0`)
    //   - Heteronuclear oxide XO (for metals / d-block / f-block) or hydride XH (for nonmetals)
    //   - For noble gases / H / O (without heteronuclear partner): compressed + equilibrium X2
    let r0_bohr = 2.0 * r_cov_bohr;
    let mut geoms = vec![TrainingGeom {
        numbers: vec![z, z],
        positions_bohr: vec![[0.0, 0.0, -0.48 * r0_bohr], [0.0, 0.0, 0.48 * r0_bohr]],
        particles: [z as usize, z as usize],
        unrestricted: false,
        partner: None,
    }];
    let mut has_hetero = false;
    if !is_noble_gas(z) {
        if is_nonmetal_hydride_partner(z) {
            if let Some(hr) = h_recipe {
                let d_xh = r_cov_bohr + LengthUnit::Angstrom.to_bohr(ELEMENTS_1_86[0].1);
                let tot = z as usize + 1;
                let (na, nb, unres) = if tot % 2 == 0 {
                    (tot / 2, tot / 2, false)
                } else {
                    (tot / 2 + 1, tot / 2, true)
                };
                geoms.push(TrainingGeom {
                    numbers: vec![z, 1],
                    positions_bohr: vec![[0.0, 0.0, 0.0], [0.0, 0.0, d_xh]],
                    particles: [na, nb],
                    unrestricted: unres,
                    partner: Some((1, hr.clone())),
                });
                has_hetero = true;
            }
        } else if z != 1 && z != 8 {
            if let Some(or) = o_recipe {
                let d_xo = r_cov_bohr + LengthUnit::Angstrom.to_bohr(ELEMENTS_1_86[7].1);
                let tot = z as usize + 8;
                let (na, nb, unres) = if tot % 2 == 0 {
                    (tot / 2, tot / 2, false)
                } else {
                    (tot / 2 + 1, tot / 2, true)
                };
                geoms.push(TrainingGeom {
                    numbers: vec![z, 8],
                    positions_bohr: vec![[0.0, 0.0, 0.0], [0.0, 0.0, d_xo]],
                    particles: [na, nb],
                    unrestricted: unres,
                    partner: Some((8, or.clone())),
                });
                has_hetero = true;
            }
        }
    }
    if !has_hetero {
        geoms.push(TrainingGeom {
            numbers: vec![z, z],
            positions_bohr: vec![[0.0, 0.0, -0.54 * r0_bohr], [0.0, 0.0, 0.54 * r0_bohr]],
            particles: [z as usize, z as usize],
            unrestricted: false,
            partner: None,
        });
    }

    // Compute converged reference energies (`TZ2P` for l_max <= 2, `TZP` for f-block where l_max+2=5).
    // If a heteronuclear partner geometry fails to converge, keep the converged geometries.
    let ref_np: u8 = if info.l_max >= 3 { 1 } else { 2 };
    let ref_spec = base_nao_json(3, ref_np, rel_str, points, Some(0.01));
    let mut converged_geoms = Vec::with_capacity(geoms.len());
    let mut ref_energies = Vec::with_capacity(geoms.len());
    for g in geoms {
        match eval_geom_energy_ev(&ctx, z, &g, &ref_spec, rel_str, points, NaoTier::Accurate) {
            Ok(e_ref) => {
                converged_geoms.push(g);
                ref_energies.push(e_ref);
            }
            Err(err) => {
                eprintln!("  [warn] Z={z} ({symbol}) skipping unconverged ref geom: {err}");
            }
        }
    }
    if converged_geoms.is_empty() {
        return Err(format!("all reference geometries failed for Z={z}"));
    }
    let geoms = converged_geoms;

    // Measure heuristic DZP baseline error (signed mean meV/atom vs heuristic TZ2P) for provenance.
    let heur_spec = base_nao_json(2, 1, rel_str, points, Some(0.01));
    let mut heur_sum = 0.0_f64;
    let mut heur_n = 0usize;
    for (g, &e_ref) in geoms.iter().zip(&ref_energies) {
        if let Ok(e) =
            eval_geom_energy_ev(&ctx, z, g, &heur_spec, rel_str, points, NaoTier::Standard)
        {
            heur_sum += 1000.0 * (e - e_ref) / (g.numbers.len() as f64);
            heur_n += 1;
        }
    }
    let heuristic_dzp_err_mev = if heur_n > 0 {
        heur_sum / (heur_n as f64)
    } else {
        0.0
    };

    // Build initial Tier-1 (`DZP`-class) candidate list:
    //   - 2nd zetas `(n+1, l)` for each valence channel
    //   - Primary polarization `(l_max+2, l_max+1)` at parent `l_max`
    //   - Outer polarization `(l_outer+2, l_outer+1)` when `l_outer < l_max`
    let mut tier1: Vec<ExtraOrbitalRecipe> = Vec::new();
    for (&l, &(n, rad)) in &info.valence {
        let rc = shell_cutoffs.get(&l).copied().unwrap_or(max_val_rc);
        tier1.push(ExtraOrbitalRecipe {
            kind: "hydrogenic".to_string(),
            n: n + 1,
            l,
            param: hydrogenic_z(n + 1, l, 1.85 * rad),
            parent_l: l,
            r_c: rc,
        });
    }
    let r_lmax = info.valence[&info.l_max].1;
    let rc_lmax = shell_cutoffs
        .get(&info.l_max)
        .copied()
        .unwrap_or(max_val_rc);
    let pol1_idx = tier1.len();
    tier1.push(ExtraOrbitalRecipe {
        kind: "hydrogenic".to_string(),
        n: info.l_max + 2,
        l: info.l_max + 1,
        param: hydrogenic_z(info.l_max + 2, info.l_max + 1, r_lmax),
        parent_l: info.l_max,
        r_c: rc_lmax,
    });
    if info.l_outer < info.l_max {
        let r_out = info.valence[&info.l_outer].1;
        let rc_out = shell_cutoffs
            .get(&info.l_outer)
            .copied()
            .unwrap_or(max_val_rc);
        tier1.push(ExtraOrbitalRecipe {
            kind: "hydrogenic".to_string(),
            n: info.l_outer + 2,
            l: info.l_outer + 1,
            param: hydrogenic_z(info.l_outer + 2, info.l_outer + 1, r_out),
            parent_l: info.l_outer,
            r_c: rc_out,
        });
    }

    // Build initial Tier-2 (`TZ2P`-class) additional functions:
    //   - Contracted 3rd zetas `(n, l)` for each valence channel
    //   - 2nd polarization `(l_max+3, l_max+2)` when `l_max + 2 <= 4`
    let mut tier2: Vec<ExtraOrbitalRecipe> = Vec::new();
    for (&l, &(n, rad)) in &info.valence {
        let rc = shell_cutoffs.get(&l).copied().unwrap_or(max_val_rc);
        tier2.push(ExtraOrbitalRecipe {
            kind: "hydrogenic".to_string(),
            n,
            l,
            param: hydrogenic_z(n, l, 0.65 * rad),
            parent_l: l,
            r_c: (0.85 * rc).max(4.0),
        });
    }
    if info.l_max + 2 <= 4 {
        tier2.push(ExtraOrbitalRecipe {
            kind: "hydrogenic".to_string(),
            n: info.l_max + 3,
            l: info.l_max + 2,
            param: hydrogenic_z(info.l_max + 3, info.l_max + 2, r_lmax),
            parent_l: info.l_max,
            r_c: rc_lmax,
        });
    }

    let mut recipe = ElementRecipe {
        symbol: symbol.to_string(),
        r_ref_bohr: (r_cov_bohr * 1000.0).round() / 1000.0,
        shell_cutoffs_bohr: shell_cutoffs,
        tier1,
        tier2,
        metrics: RecipeMetrics::default(),
    };

    // Coordinate-descent golden-section optimization of Tier 1 `z_eff` parameters.
    let mut best_t1 = eval_recipe_err_mev(
        &ctx,
        z,
        &geoms,
        &ref_energies,
        &recipe,
        NaoTier::Standard,
        rel_str,
        points,
    );
    // Optimize primary valence 2nd zetas and polarization shells in descending angular momentum order.
    let mut order: Vec<usize> = (0..recipe.tier1.len()).collect();
    order.sort_by_key(|&idx| std::cmp::Reverse(recipe.tier1[idx].l));
    for idx in order {
        let z0 = recipe.tier1[idx].param;
        let (opt_scale, opt_err) = quad_minimize_1d(0.55, 1.75, best_t1, |s| {
            let mut trial = recipe.clone();
            trial.tier1[idx].param = z0 * s;
            eval_recipe_err_mev(
                &ctx,
                z,
                &geoms,
                &ref_energies,
                &trial,
                NaoTier::Standard,
                rel_str,
                points,
            )
        });
        if opt_err < best_t1 {
            recipe.tier1[idx].param = (z0 * opt_scale * 1000.0).round() / 1000.0;
            best_t1 = opt_err;
        }
    }

    // Compare optimized hydrogenic primary polarization against core-projected perturbative
    // polarization and adopt perturbative if it beats hydrogenic by > 3 meV/atom.
    {
        let mut pert_trial = recipe.clone();
        pert_trial.tier1[pol1_idx].kind = "perturbative".to_string();
        pert_trial.tier1[pol1_idx].n = info.l_max;
        pert_trial.tier1[pol1_idx].param = 0.0;
        let pert_err = eval_recipe_err_mev(
            &ctx,
            z,
            &geoms,
            &ref_energies,
            &pert_trial,
            NaoTier::Standard,
            rel_str,
            points,
        );
        if pert_err + 3.0 < best_t1 {
            recipe = pert_trial;
            best_t1 = pert_err;
        }
    }

    // Coordinate-descent golden-section optimization of Tier 2 `z_eff` parameters.
    let mut best_t2 = eval_recipe_err_mev(
        &ctx,
        z,
        &geoms,
        &ref_energies,
        &recipe,
        NaoTier::Accurate,
        rel_str,
        points,
    );
    for idx in 0..recipe.tier2.len() {
        let z0 = recipe.tier2[idx].param;
        let (opt_scale, opt_err) = quad_minimize_1d(0.60, 1.65, best_t2, |s| {
            let mut trial = recipe.clone();
            trial.tier2[idx].param = z0 * s;
            eval_recipe_err_mev(
                &ctx,
                z,
                &geoms,
                &ref_energies,
                &trial,
                NaoTier::Accurate,
                rel_str,
                points,
            )
        });
        if opt_err < best_t2 {
            recipe.tier2[idx].param = (z0 * opt_scale * 1000.0).round() / 1000.0;
            best_t2 = opt_err;
        }
    }

    // Round all parameters cleanly for compact readable JSON.
    for ex in recipe.tier1.iter_mut().chain(recipe.tier2.iter_mut()) {
        ex.param = (ex.param * 1000.0).round() / 1000.0;
        ex.r_c = (ex.r_c * 100.0).round() / 100.0;
    }

    recipe.metrics = RecipeMetrics {
        dimer_bond_bohr: (r0_bohr * 1000.0).round() / 1000.0,
        heuristic_dzp_err_mev: (heuristic_dzp_err_mev * 10.0).round() / 10.0,
        tier1_err_mev: (best_t1 * 10.0).round() / 10.0,
        tier2_err_mev: (best_t2 * 10.0).round() / 10.0,
        max_cutoff_bohr: (max_val_rc * 100.0).round() / 100.0,
    };

    eprintln!(
        "Z={z:2} ({symbol:2}) [{rel_str:6}]: heur_DZP={:6.1} -> tier1={:6.1}, tier2={:5.1} meV/at | max_rc={:.2} Bohr | {:.1}s",
        recipe.metrics.heuristic_dzp_err_mev,
        recipe.metrics.tier1_err_mev,
        recipe.metrics.tier2_err_mev,
        recipe.metrics.max_cutoff_bohr,
        t0.elapsed().as_secs_f64()
    );
    Ok(recipe)
}

fn save_db(path: &PathBuf, db: &RecipeDatabase) {
    let tmp = path.with_extension("json.tmp");
    let text = db.to_json_pretty().expect("serialize RecipeDatabase");
    std::fs::write(&tmp, text).expect("write tmp recipe json");
    std::fs::rename(&tmp, path).expect("atomic rename recipe json");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut start: u8 = 1;
    let mut end: u8 = 86;
    let mut jobs: usize = 4;
    let mut force = false;
    let mut out_path = PathBuf::from("crates/mandacaru-basis/data/nao_recipes.json");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--start" => {
                i += 1;
                start = args[i].parse().expect("--start u8");
            }
            "--end" => {
                i += 1;
                end = args[i].parse().expect("--end u8");
            }
            "--jobs" => {
                i += 1;
                jobs = args[i].parse().expect("--jobs usize");
            }
            "--out" => {
                i += 1;
                out_path = PathBuf::from(&args[i]);
            }
            "--force" => force = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }

    let db_init = if out_path.exists() {
        let text = std::fs::read_to_string(&out_path).expect("read existing nao_recipes.json");
        RecipeDatabase::from_json_str(&text).unwrap_or(RecipeDatabase {
            version: 1,
            elements: BTreeMap::new(),
        })
    } else {
        RecipeDatabase {
            version: 1,
            elements: BTreeMap::new(),
        }
    };
    let db = Arc::new(Mutex::new(db_init));

    // Phase 0: optimize H (Z=1) and O (Z=8) first so heteronuclear XH / XO training sets
    // use their optimized recipes immediately.
    for seed_z in [1u8, 8u8] {
        if seed_z >= start && seed_z <= end {
            let already = !force
                && db
                    .lock()
                    .unwrap()
                    .elements
                    .contains_key(&seed_z.to_string());
            if !already {
                let h_rec = db.lock().unwrap().elements.get("1").cloned();
                let o_rec = db.lock().unwrap().elements.get("8").cloned();
                let rec = optimize_element(seed_z, h_rec.as_ref(), o_rec.as_ref())
                    .expect("optimize seed element");
                let mut guard = db.lock().unwrap();
                guard.elements.insert(seed_z.to_string(), rec);
                save_db(&out_path, &guard);
            }
        }
    }

    let h_rec = db.lock().unwrap().elements.get("1").cloned();
    let o_rec = db.lock().unwrap().elements.get("8").cloned();

    let mut remaining: Vec<u8> = (start..=end)
        .filter(|&z| force || !db.lock().unwrap().elements.contains_key(&z.to_string()))
        .collect();
    // Longest-processing-time-first (heaviest elements first) for balanced worker utilization.
    remaining.sort_by(|a, b| b.cmp(a));

    eprintln!(
        "Optimizing {} elements (Z={start}..={end}) with {jobs} parallel workers -> {}",
        remaining.len(),
        out_path.display()
    );

    let queue = Arc::new(Mutex::new(std::collections::VecDeque::from(remaining)));
    std::thread::scope(|s| {
        for _ in 0..jobs {
            let q = Arc::clone(&queue);
            let db_ref = Arc::clone(&db);
            let out_ref = &out_path;
            let hr = h_rec.as_ref();
            let or = o_rec.as_ref();
            s.spawn(move || loop {
                let next_z = { q.lock().unwrap().pop_front() };
                let Some(z) = next_z else {
                    break;
                };
                match optimize_element(z, hr, or) {
                    Ok(rec) => {
                        let mut guard = db_ref.lock().unwrap();
                        guard.elements.insert(z.to_string(), rec);
                        save_db(out_ref, &guard);
                    }
                    Err(err) => {
                        eprintln!("ERROR Z={z}: {err}");
                    }
                }
            });
        }
    });

    let total = db.lock().unwrap().elements.len();
    eprintln!("Done: {total} elements saved in {}", out_path.display());
}
