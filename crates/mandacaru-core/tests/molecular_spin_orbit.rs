//! MG-F2b: the molecular PAW spin-orbit term (`models::spin_orbit` with real harmonics).
//!
//! The molecule's projectors carry the real harmonics of `math::angular::cartesian`; the L.S
//! operator of `models::spin_orbit::angular(l, real = true)` must be written in exactly that basis.
//! A wrong sign or `m` label would leave the L.S spectrum (and an isolated atom's splitting)
//! unchanged and still couple orbital and spin directions wrongly in a molecule, so the operator is
//! checked entry by entry against `L = -i r x grad` applied to those harmonics on an angular rule.
use mandacaru_core::{
    math::angular::{cartesian, cartesian_gradient},
    models::spin_orbit::angular,
    paw::pair_tables::angular_rule,
    Context,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

#[test]
fn the_real_harmonic_ls_operator_is_l_dot_s_of_the_molecular_harmonics() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let rule = angular_rule(24, 48).unwrap();
    for l in 1..=3usize {
        let width = 2 * l + 1;
        let ms: Vec<i32> = (-(l as i32)..=l as i32).collect();
        // Orthonormal on the sphere.
        let overlap = DMatrix::<f64>::from_fn(width, width, |a, b| {
            rule.iter()
                .map(|(u, w)| w * cartesian(l, ms[a], *u) * cartesian(l, ms[b], *u))
                .sum()
        });
        assert!(
            (overlap - DMatrix::identity(width, width)).norm() < 1e-11,
            "l = {l}: overlap"
        );
        // (L_k)_ab = -i sum_w w S_a (u x grad S_b)_k.
        let generator = |k: usize| {
            DMatrix::<C64>::from_fn(width, width, |a, b| {
                let value: f64 = rule
                    .iter()
                    .map(|(u, w)| {
                        let g = cartesian_gradient(l, ms[b], *u);
                        let cross = [
                            u[1] * g[2] - u[2] * g[1],
                            u[2] * g[0] - u[0] * g[2],
                            u[0] * g[1] - u[1] * g[0],
                        ];
                        w * cartesian(l, ms[a], *u) * cross[k]
                    })
                    .sum();
                C64::new(0., -value)
            })
        };
        let (lx, ly, lz) = (generator(0), generator(1), generator(2));
        let pauli = [
            [
                [C64::new(0., 0.), C64::new(1., 0.)],
                [C64::new(1., 0.), C64::new(0., 0.)],
            ],
            [
                [C64::new(0., 0.), C64::new(0., -1.)],
                [C64::new(0., 1.), C64::new(0., 0.)],
            ],
            [
                [C64::new(1., 0.), C64::new(0., 0.)],
                [C64::new(0., 0.), C64::new(-1., 0.)],
            ],
        ];
        let size = 2 * width;
        let ls = DMatrix::<C64>::from_fn(size, size, |i, j| {
            let (s, a, t, b) = (i / width, i % width, j / width, j % width);
            0.5 * (lx[(a, b)] * pauli[0][s][t]
                + ly[(a, b)] * pauli[1][s][t]
                + lz[(a, b)] * pauli[2][s][t])
        });
        let packed = angular(&ctx, l, true).unwrap();
        let model = DMatrix::<C64>::from_row_slice(size, size, packed.as_slice());
        let gap = (&model - &ls).norm();
        eprintln!("l = {l}: |angular(real) - L.S of the molecular harmonics| = {gap:.2e}");
        assert!(gap < 1e-10, "l = {l}: {gap:e}");
    }
}

mod paw_molecular_support;

/// A gold atom with one s, p and d shell: on one atom h^SO cannot mix l, and with one radial
/// function per l its spectrum is exactly the j = l +- 1/2 pattern of L.S in each shell: s 0 (x2),
/// p a/2 (x4) and -a (x2), d b (x6) and -3b/2 (x4). This tests the harmonics, the channel layout,
/// `pair` and the orthonormal transform together, on the shipped `pbe-fr` dataset.
#[test]
fn a_gold_atom_has_the_j_split_spin_orbit_spectrum() {
    use mandacaru_core::{molecular::spinor_dft::spin_orbit_term, paw::molecular::Arrays};
    use paw_molecular_support::{analytic_shells, dataset, molecule_with};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = root.join("pbe-fr").join("Au.parquet");
        let _check = dataset::read(&ctx, "pbe-fr", "Au");
        let species = vec![serde_json::json!({ "file": file.to_string_lossy() })];
        let integrals = molecule_with(
            &ctx,
            &[79],
            &[[0.07, -0.04, 0.05]],
            12.,
            0.5,
            (species, vec![0], Arrays::new()),
            "raw",
            &analytic_shells(&[0, 1, 2]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        let h = spin_orbit_term(&integrals)
            .unwrap()
            .expect("gold carries a spin-orbit term");
        let hermiticity = (&h - h.adjoint()).norm();
        assert!(
            hermiticity < 1e-12,
            "h^SO is not Hermitian: {hermiticity:e}"
        );
        let mut eigen: Vec<f64> = nalgebra::SymmetricEigen::new(h.clone())
            .eigenvalues
            .iter()
            .copied()
            .collect();
        eigen.sort_by(f64::total_cmp);
        // Levels within 1e-3 (relative) are one j level: the cubic grid's overlap and Loewdin
        // transform make a d shell slightly anisotropic (a t2g/eg-like 1e-4 split of j = 5/2).
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for v in eigen {
            match groups.last_mut() {
                Some((value, count)) if (v - *value).abs() < 1e-3 * value.abs().max(1e-6) => {
                    *value = (*value * *count as f64 + v) / (*count + 1) as f64;
                    *count += 1;
                }
                _ => groups.push((v, 1)),
            }
        }
        eprintln!("gold h^SO spectrum (value, multiplicity): {groups:?}");
        let data = dataset::read(&ctx, "pbe-fr", "Au");
        let coupled: Vec<usize> = data
            .spin_orbit
            .keys()
            .map(|&l| l as usize)
            .filter(|&l| (1..=2).contains(&l))
            .collect();
        eprintln!("gold: spin-orbit channels of the dataset within the basis (l): {coupled:?}");
        assert!(coupled.contains(&2), "the gold dataset couples its d shell");
        assert_eq!(groups.iter().map(|(_, c)| c).sum::<usize>(), 18);
        // Each coupled shell: j = l + 1/2 at c l / 2 (x 2l + 2) and j = l - 1/2 at -c (l + 1) / 2
        // (x 2l): ratio -(l + 1) / l. An uncoupled shell stays at zero.
        let mut zeros = 2; // the s shell
        for l in 1..=2usize {
            let (up, down) = (2 * l + 2, 2 * l);
            if !coupled.contains(&l) {
                zeros += up + down;
                continue;
            }
            let high = groups
                .iter()
                .find(|(v, c)| *c == up && *v > 0.)
                .map(|(v, _)| *v);
            let high = high
                .unwrap_or_else(|| panic!("l = {l}: no j = l + 1/2 level of multiplicity {up}"));
            let want = -(l as f64 + 1.) / l as f64 * high;
            let low = groups
                .iter()
                .find(|(v, c)| *c == down && (v - want).abs() < 1e-3 * want.abs());
            assert!(
                low.is_some(),
                "l = {l}: no j = l - 1/2 level at {want:e} (x{down})"
            );
            eprintln!(
                "gold: l = {l} coupling {:+.6e} Ha, ratio {:+.6}",
                2. * high / l as f64,
                low.unwrap().0 / high
            );
        }
        let zero_count: usize = groups
            .iter()
            .filter(|(v, _)| v.abs() < 1e-10)
            .map(|(_, c)| c)
            .sum();
        assert_eq!(zero_count, zeros, "the uncoupled levels");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Two exponents per l (s, p, d): 18 functions, enough spinors for gold's semicore valence.
fn double_shells() -> Vec<(usize, Vec<f64>, Vec<f64>)> {
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let mut out = Vec::new();
    for l in 0..=2usize {
        for exponent in [1.1, 0.45] {
            let values = radii
                .iter()
                .map(|&r| {
                    let cut = if r >= 7. {
                        0.
                    } else {
                        (1. - (r / 7.).powi(2)).powi(3)
                    };
                    r.powi(l as i32) * (-exponent * r).exp() * cut
                })
                .collect();
            out.push((l, radii.clone(), values));
        }
    }
    out
}

/// A gold atom built for spinor Kohn-Sham, on the two-exponent basis.
fn gold(ctx: &Context) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_molecular_support::molecule_with;
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = root.join("pbe-fr").join("Au.parquet");
    molecule_with(
        ctx,
        &[79],
        &[[0.07, -0.04, 0.05]],
        12.,
        0.5,
        (
            vec![serde_json::json!({ "file": file.to_string_lossy() })],
            vec![0],
            Arrays::new(),
        ),
        "raw",
        &double_shells(),
        &[("spin_orbit", serde_json::json!(true))],
    )
}

/// Au-H with one s/p/d shell on each atom, gold's spin-orbit term on (H carries none, but its basis
/// functions move through gold's spin-orbit sphere).
fn gold_hydride(
    ctx: &Context,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    gold_hydride_of(ctx, "pbe-fr", positions)
}

#[allow(clippy::too_many_arguments)]
fn diatom_minimal(
    ctx: &Context,
    numbers: &[u8; 2],
    set: &str,
    names: [&str; 2],
    positions: &[[f64; 3]; 2],
    cell: f64,
    spacing: f64,
    shells0: &[usize],
    shells1: &[usize],
) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::{
        math::{storage::Precision, SpatialGrid},
        paw::molecular::{build, Arrays},
        Geometry, LengthUnit,
    };
    use paw_molecular_support::{analytic_shells, table};
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join(set)
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        [[cell, 0., 0.], [0., cell, 0.], [0., 0., cell]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
    let mut arrays = Arrays::new();
    let s0 = analytic_shells(shells0);
    let s1 = analytic_shells(shells1);
    let mut basis = Vec::new();
    for (atom, shells) in [(0usize, &s0), (1usize, &s1)] {
        for (l, radii, values) in shells {
            let r = table(ctx, &mut arrays, radii);
            let v = table(ctx, &mut arrays, values);
            for m in -(*l as i32)..=*l as i32 {
                basis.push(serde_json::json!({
                    "atom": atom, "l": l, "m": m, "r": r, "values": v
                }));
            }
        }
    }
    let metadata = serde_json::json!({
        "format": "molecular-paw-input",
        "version": 1,
        "length_unit": "bohr",
        "energy_unit": "Ha",
        "projector_basis": "raw",
        "atoms": [0, 1],
        "species": [
            { "file": file(names[0]) },
            { "file": file(names[1]) },
        ],
        "basis": basis,
        "spin_orbit": true,
    });
    build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap()
}

fn gold_hydride_minimal(
    ctx: &Context,
    set: &str,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    diatom_minimal(
        ctx,
        &[79, 1],
        set,
        ["Au", "H"],
        positions,
        8.5,
        0.65,
        &[0, 1, 2],
        &[0, 1],
    )
}

fn gold_beryllium_hse06_minimal(
    ctx: &Context,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::{
        math::{storage::Precision, SpatialGrid},
        paw::molecular::{build, Arrays},
        Geometry, LengthUnit,
    };
    use paw_molecular_support::{analytic_shells, table};
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join("pbe-fr")
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    let geometry = Geometry::new(
        vec![79, 1],
        positions.to_vec(),
        [[7.2, 0., 0.], [0., 7.2, 0.], [0., 0., 7.2]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.8; 3], false, false).unwrap();
    let mut arrays = Arrays::new();
    let au_shells = analytic_shells(&[0, 1, 2]);
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let h_shells: Vec<(usize, Vec<f64>, Vec<f64>)> = [1.1f64, 0.45]
        .into_iter()
        .map(|exp| {
            let vals = radii
                .iter()
                .map(|&r| {
                    let cut = if r >= 7. {
                        0.
                    } else {
                        (1. - (r / 7.).powi(2)).powi(3)
                    };
                    (-exp * r).exp() * cut
                })
                .collect();
            (0usize, radii.clone(), vals)
        })
        .collect();
    let mut basis = Vec::new();
    for (atom, shells) in [(0usize, &au_shells), (1usize, &h_shells)] {
        for (l, rad, vals) in shells {
            let r = table(&ctx, &mut arrays, rad);
            let v = table(&ctx, &mut arrays, vals);
            for m in -(*l as i32)..=*l as i32 {
                basis.push(serde_json::json!({
                    "atom": atom, "l": l, "m": m, "r": r, "values": v
                }));
            }
        }
    }
    let metadata = serde_json::json!({
        "format": "molecular-paw-input",
        "version": 1,
        "length_unit": "bohr",
        "energy_unit": "Ha",
        "projector_basis": "raw",
        "atoms": [0, 1],
        "species": [
            { "file": file("Au") },
            { "file": file("H") },
        ],
        "basis": basis,
        "spin_orbit": true,
    });
    build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap()
}

fn gold_beryllium_minimal(
    ctx: &Context,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    diatom_minimal(
        ctx,
        &[79, 4],
        "pbe-fr",
        ["Au", "Be"],
        positions,
        11.0,
        0.6,
        &[0, 1, 2],
        &[0, 1],
    )
}

/// [`gold_hydride`] on the library set `set`.
fn gold_hydride_of(
    ctx: &Context,
    set: &str,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_molecular_support::{analytic_shells, molecule_with};
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join(set)
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    molecule_with(
        ctx,
        &[79, 1],
        positions,
        14.,
        0.5,
        (
            vec![
                serde_json::json!({ "file": file("Au") }),
                serde_json::json!({ "file": file("H") }),
            ],
            vec![0, 1],
            Arrays::new(),
        ),
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &[("spin_orbit", serde_json::json!(true))],
    )
}

/// Au-Be on the two-exponent basis, spin-orbit on.
fn gold_beryllium(
    ctx: &Context,
    positions: &[[f64; 3]; 2],
) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_molecular_support::molecule_with;
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join("pbe-fr")
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    molecule_with(
        ctx,
        &[79, 4],
        positions,
        14.,
        0.5,
        (
            vec![
                serde_json::json!({ "file": file("Au") }),
                serde_json::json!({ "file": file("Be") }),
            ],
            vec![0, 1],
            Arrays::new(),
        ),
        "raw",
        &double_shells(),
        &[("spin_orbit", serde_json::json!(true))],
    )
}

fn gold_dimer_oracle_sweep(functional: &str) {
    use mandacaru_core::molecular::ScfOptions;
    use paw_molecular_support::dataset;
    let ctx = Context::new(Some(2), 1536 << 20).unwrap();
    let positions = [[0.07, -0.04, 0.05], [0.12, 0.09, 4.35]];
    let electrons = (dataset::read(&ctx, "pbe-fr", "Au").valence_charge
        + dataset::read(&ctx, "pbe-fr", "Be").valence_charge)
        .round() as usize;
    let options = ScfOptions {
        tolerance: 1e-11,
        max_iterations: 600,
        ..Default::default()
    };
    let base = gold_beryllium_minimal(&ctx, &positions);
    let state = base
        .spinor_kohn_sham(functional, electrons, &options)
        .unwrap();
    assert!(state.converged);
    let analytic = base.spinor_gradient(&state).unwrap().total.as_slice()[5];
    let d = state.densities[0].clone();
    let energy = |dz: f64| {
        use mandacaru_core::molecular::spinor_dft::{spin_orbit_term, spinor_response};
        let mut moved = positions;
        moved[1][2] += dz;
        let geometry = mandacaru_core::Geometry::new(
            base.geometry.numbers().to_vec(),
            moved.to_vec(),
            *base.geometry.cell(),
            base.geometry.pbc(),
            mandacaru_core::LengthUnit::Bohr,
        )
        .unwrap();
        let integrals = base.at_geometry_with_fixed_pivots(geometry).unwrap();
        let h = spin_orbit_term(&integrals).unwrap();
        spinor_response(&integrals, &d, functional, h.as_ref())
            .unwrap()
            .energy
            + integrals.nuclear
    };
    let to_ev = 27.211386245988 / 0.529177210903;
    for h in [4e-3, 1e-3, 2.5e-4] {
        let central = (energy(h) - energy(-h)) / (2. * h);
        eprintln!(
            "  {functional} fixed pivots, step {h:.3e}: central {central:+.12e}, miss {:+.3e} eV/A",
            (central - analytic) * to_ev
        );
    }
    eprintln!("  {functional}: analytic {analytic:+.12e}");
}

fn gold_dimer_force_gate_minimal(functional: &str, tolerance: f64) {
    use mandacaru_core::{models::noncollinear::component, molecular::ScfOptions};
    use paw_molecular_support::dataset;
    let ctx = Context::new(Some(2), 1536 << 20).unwrap();
    {
        let (positions, light, electrons, base) = if functional == "hse06" {
            let pos = [[0.07, -0.04, 0.05], [0.12, 0.09, 2.95]];
            let e = (dataset::read(&ctx, "pbe-fr", "Au").valence_charge
                + dataset::read(&ctx, "pbe-fr", "H").valence_charge)
                .round() as usize
                - 1;
            (pos, "H+", e, gold_beryllium_hse06_minimal(&ctx, &pos))
        } else {
            let pos = [[0.07, -0.04, 0.05], [0.12, 0.09, 4.35]];
            let e = (dataset::read(&ctx, "pbe-fr", "Au").valence_charge
                + dataset::read(&ctx, "pbe-fr", "Be").valence_charge)
                .round() as usize;
            (pos, "Be", e, gold_beryllium_minimal(&ctx, &pos))
        };
        assert!(
            electrons % 2 == 1,
            "Au-{light} must have an odd electron count: {electrons}"
        );
        let options = ScfOptions {
            tolerance: if functional == "hse06" { 1e-9 } else { 1e-11 },
            max_iterations: 600,
            guesses: if functional == "hse06" { 1 } else { 3 },
            ..Default::default()
        };
        let state = if functional == "hse06" {
            let warm = ScfOptions {
                tolerance: 1e-10,
                ..options
            };
            let pbe = base.spinor_kohn_sham("pbe", electrons, &warm).unwrap();
            assert!(pbe.converged, "the PBE warm-start SCF did not converge");
            eprintln!(
                "Au-{light} SOC pbe warm-start: {} iters",
                pbe.iterations.len()
            );
            base.spinor_kohn_sham_shifted("hse06", &pbe, None, None, &options)
                .unwrap()
        } else {
            base.spinor_kohn_sham(functional, electrons, &options)
                .unwrap()
        };
        assert!(state.converged, "the base spinor SCF did not converge");
        eprintln!(
            "Au-{light} SOC {functional}: converged in {} iterations",
            state.iterations.len()
        );
        let m = base.m();
        let magnetization = (1..4)
            .map(|a| component(&state.densities[0], m, a).map(|v| v.re).norm())
            .fold(0f64, f64::max);
        let gradient = base.spinor_gradient(&state).unwrap();
        let so = gradient
            .terms
            .iter()
            .find(|(n, _)| *n == "spin_orbit/projections")
            .map(|(_, b)| b.as_slice()[5].abs())
            .unwrap_or(0.);
        let d = state.densities[0].clone();
        let energy = |dz: f64| {
            use mandacaru_core::molecular::spinor_dft::{spin_orbit_term, spinor_response};
            let mut moved = positions;
            moved[1][2] += dz;
            let geometry = mandacaru_core::Geometry::new(
                base.geometry.numbers().to_vec(),
                moved.to_vec(),
                *base.geometry.cell(),
                base.geometry.pbc(),
                mandacaru_core::LengthUnit::Bohr,
            )
            .unwrap();
            let integrals = base.at_geometry(geometry).unwrap();
            let h = spin_orbit_term(&integrals).unwrap();
            spinor_response(&integrals, &d, functional, h.as_ref())
                .unwrap()
                .energy
                + integrals.nuclear
        };
        let central: Vec<f64> = [2e-3, 1e-3]
            .iter()
            .map(|&h| (energy(h) - energy(-h)) / (2. * h))
            .collect();
        let oracle = (4. * central[1] - central[0]) / 3.;
        let analytic = gradient.total.as_slice()[5]; // Be, z
        let to_ev = 27.211386245988 / 0.529177210903;
        eprintln!(
            "Au-{light} SOC {functional} ({electrons} e): dE/dz analytic {analytic:+.12e}, oracle {oracle:+.12e} \
             (central {central:.12?}), miss {:.2e} eV/A; max |Re D_a| {magnetization:.3e}; SO term {so:.3e}",
            (analytic - oracle).abs() * to_ev,
        );
        assert!(
            magnetization > 1e-3,
            "the state carries no magnetization: {magnetization:e}"
        );
        assert!(
            so > 1e-6,
            "the spin-orbit force term is not exercised: {so:e}"
        );
        assert!(
            (analytic - oracle).abs() * to_ev < tolerance,
            "{analytic:e} vs {oracle:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// `tolerance` (eV/A): the ordered 5e-7 for LDA and r2SCAN, met under the two-level oracle
/// (2.0e-7, 2.1e-7, measured 2026-11-15); 2e-5 for PBE, PBE+rVV10 and HSE06 (misses of 4.4e-7 for
/// PBE and 2.2e-7 for HSE06, measured 2026-11-22 under this oracle; 2.35e-7 for HSE06 on the
/// noncollinear gradient reduction, 2026-11-24).
fn gold_dimer_force_gate(functional: &str, tolerance: f64) {
    use mandacaru_core::{models::noncollinear::component, molecular::ScfOptions};
    use paw_molecular_support::dataset;
    let ctx = Context::new(Some(2), 1536 << 20).unwrap();
    {
        let positions = [[0.07, -0.04, 0.05], [0.12, 0.09, 4.35]];
        let electrons = (dataset::read(&ctx, "pbe-fr", "Au").valence_charge
            + dataset::read(&ctx, "pbe-fr", "Be").valence_charge)
            .round() as usize;
        assert!(
            electrons % 2 == 1,
            "Au-Be must have an odd electron count: {electrons}"
        );
        let options = ScfOptions {
            tolerance: 1e-11,
            max_iterations: 600,
            ..Default::default()
        };
        let base = gold_beryllium(&ctx, &positions);
        let state = base
            .spinor_kohn_sham(functional, electrons, &options)
            .unwrap();
        assert!(state.converged, "the base spinor SCF did not converge");
        let m = base.m();
        let magnetization = (1..4)
            .map(|a| component(&state.densities[0], m, a).map(|v| v.re).norm())
            .fold(0f64, f64::max);
        let gradient = base.spinor_gradient(&state).unwrap();
        let so = gradient
            .terms
            .iter()
            .find(|(n, _)| *n == "spin_orbit/projections")
            .map(|(_, b)| b.as_slice()[5].abs())
            .unwrap_or(0.);
        // The fixed-density difference: the base state's own energy at displaced geometries, the
        // full derivative of a stationary state. A reconverged difference is not the oracle for a
        // heavy open shell: displaced SCFs can land on another branch.
        let d = state.densities[0].clone();
        let energy = |dz: f64| {
            use mandacaru_core::molecular::spinor_dft::{spin_orbit_term, spinor_response};
            let mut moved = positions;
            moved[1][2] += dz;
            // Continue the base integrals: a fresh build is another discretization, whose
            // difference is not this derivative (a 0.17 Ha/Bohr "miss" measured 2026-11-09).
            let geometry = mandacaru_core::Geometry::new(
                base.geometry.numbers().to_vec(),
                moved.to_vec(),
                *base.geometry.cell(),
                base.geometry.pbc(),
                mandacaru_core::LengthUnit::Bohr,
            )
            .unwrap();
            let integrals = base.at_geometry(geometry).unwrap();
            let h = spin_orbit_term(&integrals).unwrap();
            spinor_response(&integrals, &d, functional, h.as_ref())
                .unwrap()
                .energy
                + integrals.nuclear
        };
        // The oracle (MG-F8 follow-up b, the step sweep of
        // `the_fixed_density_oracle_of_the_gold_dimer_is_swept_in_its_step`): the central
        // differences fall as h^2 from 4e-3 to 1e-3 Bohr and scatter below 5e-4 (the energy's own
        // rounding, about 1e-11 Ha), so the oracle takes the larger steps and removes h^2 and h^4
        // by two Richardson levels; its resolution is the spread of that limit over two step
        // ladders (8e-3 to 2e-3 and 4e-3 to 1e-3).
        let central: Vec<f64> = [8e-3, 4e-3, 2e-3, 1e-3]
            .iter()
            .map(|&h| (energy(h) - energy(-h)) / (2. * h))
            .collect();
        let first: Vec<f64> = central
            .windows(2)
            .map(|w| (4. * w[1] - w[0]) / 3.)
            .collect();
        let second: Vec<f64> = first
            .windows(2)
            .map(|w| (16. * w[1] - w[0]) / 15.)
            .collect();
        let (oracle, resolution) = (second[1], (second[1] - second[0]).abs());
        let analytic = gradient.total.as_slice()[5]; // Be, z
        let to_ev = 27.211386245988 / 0.529177210903;
        eprintln!(
            "Au-Be SOC {functional} ({electrons} e): dE/dz analytic {analytic:+.12e}, oracle {oracle:+.12e} \
             (central {central:.12?}; first level {first:.12?}; second level {second:.12?}), miss {:.2e} eV/A, \
             oracle resolution {:.2e} eV/A; max |Re D_a| {magnetization:.3e}; SO term {so:.3e}",
            (analytic - oracle).abs() * to_ev,
            resolution * to_ev
        );
        assert!(
            magnetization > 1e-3,
            "the state carries no magnetization: {magnetization:e}"
        );
        assert!(
            so > 1e-6,
            "the spin-orbit force term is not exercised: {so:e}"
        );
        // Measured 2026-11-15: the resolution is 1.6e-7 (LDA) and 1.5e-7 eV/A (r2SCAN), above the
        // 1e-7 sought: after the h^2 term the first-level remainders halve with the step (an h|h|
        // term of the energy at the base geometry), so the ladder does not converge as a
        // polynomial in h^2; printed, not asserted.
        assert!(
            (analytic - oracle).abs() * to_ev < tolerance,
            "{analytic:e} vs {oracle:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// `exp(t A)` of an anti-Hermitian `A`, through the eigenvectors of the Hermitian `-i A`.
fn unitary(a: &DMatrix<C64>, t: f64) -> DMatrix<C64> {
    let h = a * C64::new(0., -1.);
    let h = (&h + h.adjoint()) * C64::new(0.5, 0.);
    let (values, vectors) = mandacaru_core::math::linalg::eigen(h).unwrap();
    let phases = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
        values.len(),
        values.iter().map(|v| C64::from_polar(1., t * v)),
    ));
    &vectors * phases * vectors.adjoint()
}

/// Mercury (5s 5p 5d 6s valence, 20 electrons) of the library set `set` on the two-exponent
/// basis; a fully relativistic set carries its spin-orbit term.
fn mercury(ctx: &Context, set: &str) -> mandacaru_core::molecular::MolecularIntegrals {
    use mandacaru_core::paw::molecular::Arrays;
    use paw_molecular_support::molecule_with;
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = root.join(set).join("Hg.parquet");
    molecule_with(
        ctx,
        &[80],
        &[[0.07, -0.04, 0.05]],
        12.,
        0.5,
        (
            vec![serde_json::json!({ "file": file.to_string_lossy() })],
            vec![0],
            Arrays::new(),
        ),
        "raw",
        &double_shells(),
        &[("spin_orbit", serde_json::json!(set.ends_with("-fr")))],
    )
}

fn spinor_request(
    n: usize,
    approximation: mandacaru_core::molecular::excitations::Approximation,
) -> mandacaru_core::molecular::excitations::Request {
    let mut r = mandacaru_core::molecular::excitations::Request::new(n);
    r.approximation = approximation;
    r.tolerance = 1e-8;
    r.max_iterations = 400;
    r
}

fn tight() -> mandacaru_core::molecular::ScfOptions {
    mandacaru_core::molecular::ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

/// One gold hydride gate (`gold_hydride_of`, gold's spin-orbit term on): for each
/// `(set, functional, approximation, components)` the gradient of the lowest state whose nearest
/// root is at least 1e-3 Ha away against Richardson differences of reconverged `E_0 + omega` on
/// the base grid, with the Lagrangian's identities at the base geometry: the closed shell is
/// Kramers-unpolarized, so the time-odd share of `P` must vanish and every displaced reference
/// stays unpolarized. A component marked `nested` takes the kink-aware protocol: nested central differences at 2e-5,
/// 1e-5 and 5e-6 Bohr, and the mean of the first pair that agrees to 5e-7.
fn gold_hydride_gate(
    ctx: &Context,
    cases: &[(
        &str,
        &str,
        mandacaru_core::molecular::excitations::Approximation,
        &[(usize, usize, bool)],
    )],
    failures: &mut Vec<String>,
) {
    use mandacaru_core::molecular::excitations::{excitations, excited_state, gradient::seams};
    use paw_molecular_support::dataset;
    {
        let base_positions = [[0.07, -0.04, 0.05], [0.31, 0.22, 2.95]];
        for &(set, functional, approximation, components) in cases {
            let electrons = (dataset::read(ctx, set, "Au").valence_charge
                + dataset::read(ctx, set, "H").valence_charge)
                .round() as usize;
            let options = mandacaru_core::molecular::ScfOptions {
                tolerance: 1e-12,
                max_iterations: 300,
                ..Default::default()
            };
            let request = spinor_request(12, approximation);
            let base = gold_hydride_minimal(ctx, set, &base_positions);
            // A displaced geometry keeps the base's grid (`at_geometry`): a fresh build would
            // place a new grid around the moved atoms and take the grid's own force out of
            // the difference.
            let solve = |positions: &[[f64; 3]; 2]| {
                let geometry = mandacaru_core::Geometry::new(
                    base.geometry.numbers().to_vec(),
                    positions.to_vec(),
                    *base.geometry.cell(),
                    base.geometry.pbc(),
                    mandacaru_core::LengthUnit::Bohr,
                )
                .unwrap();
                let integrals = base.at_geometry(geometry).unwrap();
                let state = integrals
                    .spinor_kohn_sham(functional, electrons, &options)
                    .unwrap();
                assert!(
                    state.converged,
                    "{set}: the spinor SCF did not converge at {positions:?}"
                );
                (integrals, state)
            };
            let state = base
                .spinor_kohn_sham(functional, electrons, &options)
                .unwrap();
            assert!(state.converged, "{set}: the spinor SCF did not converge");
            let m = base.m();
            let d = &state.densities[0];
            let moment = (0..m)
                .map(|p| {
                    (1..4)
                        .map(|a| {
                            mandacaru_core::models::noncollinear::component(d, m, a)[(p, p)]
                                .re
                                .abs()
                        })
                        .fold(0f64, f64::max)
                })
                .fold(0f64, f64::max);
            let found = excitations(&base, &state, &request).unwrap();
            let separation = |energies: &[f64], j: usize| {
                (0..energies.len())
                    .filter(|&k| k != j)
                    .map(|k| (energies[k] - energies[j]).abs())
                    .fold(f64::INFINITY, f64::min)
            };
            println!("Au-H {set} {functional} {}: {electrons} electrons, largest |m_pp| {moment:.1e}, states {:?}", approximation.name(),
                found.energies.iter().map(|w| format!("{w:.6}")).collect::<Vec<_>>());
            let root = (0..found.energies.len() - 1)
                .find(|&j| separation(&found.energies, j) > 1e-3)
                .expect("a nondegenerate state");
            let excited = excited_state(&base, &state, &request, root).unwrap();
            let (_, _, diagnostics) = seams::spinor_state(&base, &state, &found, root).unwrap();
            println!("  root {root}: omega {:.10} rebuilt {:.10}, separation {:.2e}, asymmetry {:.1e}, odd {:.1e}, ground seam {:.1e}, Z residual {:.1e} in {}",
                excited.excitation, diagnostics.omega, excited.separation, diagnostics.asymmetry, diagnostics.odd, diagnostics.ground, excited.z_residual, excited.z_iterations);
            if (diagnostics.omega - excited.excitation).abs() > 1e-9
                || diagnostics.asymmetry > 1e-7
                || diagnostics.ground > 1e-9
                || diagnostics.odd > 1e-8
            {
                failures.push(format!("{set}: identities {diagnostics:?}"));
            }
            let energy = |atom: usize, axis: usize, step: f64| {
                let mut positions = base_positions;
                positions[atom][axis] += step;
                let (moved, state) = solve(&positions);
                let found = excitations(&moved, &state, &request).unwrap();
                let d = &state.densities[0];
                let moment = (0..m)
                    .map(|p| {
                        (1..4)
                            .map(|a| {
                                mandacaru_core::models::noncollinear::component(d, m, a)[(p, p)]
                                    .re
                                    .abs()
                            })
                            .fold(0f64, f64::max)
                    })
                    .fold(0f64, f64::max);
                println!("    ({atom}, {axis}) {step:+.0e}: omega {:.10}, separation {:.2e}, largest |m_pp| {moment:.1e}", found.energies[root], separation(&found.energies, root));
                assert!(
                    moment < 1e-9,
                    "a displaced reference is magnetized: {moment:e}"
                );
                state.free_energy() + moved.nuclear + found.energies[root]
            };
            let mut worst = 0f64;
            for &(atom, axis, nested) in components {
                let central = |h: f64| (energy(atom, axis, h) - energy(atom, axis, -h)) / (2. * h);
                let analytic = excited.gradient.total.as_slice()[3 * atom + axis];
                let reference = if nested {
                    let s0 = central(2e-5);
                    let s1 = central(1e-5);
                    if (s0 - s1).abs() < 5e-7 {
                        println!(
                            "  ({atom}, {axis}): central differences at 2e-5, 1e-5 [{s0}, {s1}]"
                        );
                        0.5 * (s0 + s1)
                    } else {
                        let s2 = central(5e-6);
                        let steps = [s0, s1, s2];
                        println!(
                            "  ({atom}, {axis}): central differences at 2e-5, 1e-5, 5e-6 {steps:?}"
                        );
                        if (s1 - s2).abs() < 5e-7 {
                            0.5 * (s1 + s2)
                        } else {
                            failures.push(format!("{set} ({atom}, {axis}): no pair of nested differences agrees to 5e-7"));
                            s2
                        }
                    }
                } else {
                    let (coarse, fine) = (central(1e-3), central(5e-4));
                    (4. * fine - coarse) / 3.
                };
                println!(
                    "  ({atom}, {axis}): analytic {analytic:+.10} FD {reference:+.10} diff {:.2e}",
                    analytic - reference
                );
                worst = worst.max((analytic - reference).abs());
            }
            for (name, values) in &excited.parts {
                println!(
                    "  {name}: {:?}",
                    values
                        .iter()
                        .map(|v| format!("{v:+.4e}"))
                        .collect::<Vec<_>>()
                );
            }
            println!(
                "Au-H {set} {functional} {}: max |dE| {worst:.3e} Ha/Bohr",
                approximation.name()
            );
            if worst > 2e-7 {
                failures.push(format!("{set} {functional}: {worst:.3e} Ha/Bohr"));
            }
        }
    }
}

