//! The density fit of the exact exchange of a NAO-AE crystal (`"fit"` in the specification,
//! `two_body={"method": "ri-v"}`): the Coulomb-metric fit of the pair densities by auxiliary
//! functions summed over the lattice images reproduces the energy, the forces and the stress of
//! the pair-density route of a hybrid within the error of the fit, for the collinear and the
//! spinor solve, the Coulomb and the short-range kernel, and at float32.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve_with_forces, Problem},
    Options,
};
use mandacaru_molecular::real::MolecularReal;

/// The H2 crystal of the other crystal tests: a 5 Bohr cube, the bond along z.
fn problem(functional: &str, fit: Option<&str>, spinor: bool) -> Problem {
    let fit = fit.map_or(String::new(), |f| format!(r#","fit":{f}"#));
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        spec: format!(
            r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"{fit}}}"#
        ),
        options: Options {
            functional: functional.into(),
            mesh: [1, 1, 1],
            spinor,
            tolerance: 1e-9,
            max_iterations: 100,
            ..Default::default()
        },
    }
}

/// Auxiliary functions kept few so that a Poisson solve per function stays cheap: the on-site
/// product and one `p` function.
const FEW: &str = r#"{"method":"ri-v","extra":[[1,1.5]]}"#;
const FEWER: &str = r#"{"method":"ri-v","extra":[[0,1.5]]}"#;
/// The short-range kernel wants more `s` functions.
const SHORT: &str = r#"{"method":"ri-v","extra":[[0,1.0],[0,2.0],[1,1.5]]}"#;

type Derivatives = (f64, f64, Option<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)>);

fn run<R: MolecularReal>(problem: &Problem, forces: bool, stress: bool) -> Derivatives {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let (out, derivatives) = solve_with_forces::<R>(&ctx, problem, forces, stress).unwrap();
    assert!(out.converged);
    (out.energy, out.exact_exchange, derivatives)
}

#[test]
fn the_fitted_pbe0_energy_and_forces_of_an_h2_crystal_follow_the_pair_route() {
    let (e0, x0, d0) = run::<f64>(&problem("pbe0", None, false), true, false);
    let (e1, x1, d1) = run::<f64>(&problem("pbe0", Some(FEW), false), true, false);
    let (f0, f1) = (d0.unwrap().0, d1.unwrap().0);
    println!(
        "dE {:.2e} dEx {:.2e} F {:.7} {:.7}",
        e1 - e0,
        x1 - x0,
        f0[1][2],
        f1[1][2]
    );
    assert!((e1 - e0).abs() < 1e-4, "{e0} {e1}");
    assert!((x1 - x0).abs() < 1e-4, "{x0} {x1}");
    // The bond is along z: the forces on the two atoms are equal and opposite, along z only.
    for f in &f1 {
        assert!(f[0].abs() < 1e-9 && f[1].abs() < 1e-9);
    }
    assert!((f1[0][2] + f1[1][2]).abs() < 1e-9);
    assert!(
        (f1[1][2] - f0[1][2]).abs() < 5e-5,
        "{} {}",
        f0[1][2],
        f1[1][2]
    );
}

#[test]
fn the_fitted_stress_of_a_pbe0_h2_crystal_follows_the_pair_route() {
    let (_, _, d0) = run::<f64>(&problem("pbe0", None, false), false, true);
    let (_, _, d1) = run::<f64>(&problem("pbe0", Some(FEWER), false), false, true);
    let (s0, s1) = (d0.unwrap().1.unwrap(), d1.unwrap().1.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((s0[i][j] - s1[i][j]).abs() < 2e-6, "{i}{j} {s0:?} {s1:?}");
        }
    }
    // The cube is symmetric about the bond.
    assert!((s1[0][0] - s1[1][1]).abs() < 1e-12);
}

#[test]
fn the_fit_on_the_symmetry_wedge_gives_the_energy_forces_and_stress_of_the_whole_grid() {
    // The field contractions, the strain sums and the Hartree map of the fit run on the points
    // irreducible under the space group, with the orbit weights; the group average of the
    // forces and the stress completes them: the same numbers as the sweep of every point.
    let whole = problem("pbe0", Some(FEWER), false);
    let mut wedge = whole.clone();
    wedge.options.symmetry = true;
    let (e0, x0, d0) = run::<f64>(&whole, true, true);
    let (e1, x1, d1) = run::<f64>(&wedge, true, true);
    println!("wedge dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!(
        (e1 - e0).abs() < 1e-9 && (x1 - x0).abs() < 1e-9,
        "{e0} {e1}"
    );
    let (d0, d1) = (d0.unwrap(), d1.unwrap());
    for a in 0..2 {
        for k in 0..3 {
            assert!(
                (d0.0[a][k] - d1.0[a][k]).abs() < 1e-8,
                "{:?} {:?}",
                d0.0,
                d1.0
            );
        }
    }
    let (s0, s1) = (d0.1.unwrap(), d1.1.unwrap());
    for i in 0..3 {
        for j in 0..3 {
            assert!((s0[i][j] - s1[i][j]).abs() < 1e-8, "{i}{j} {s0:?} {s1:?}");
        }
    }
}

#[test]
fn the_fitted_hse06_energy_of_an_h2_crystal_follows_the_pair_route() {
    let (e0, x0, _) = run::<f64>(&problem("hse06", None, false), false, false);
    let (e1, x1, _) = run::<f64>(&problem("hse06", Some(SHORT), false), false, false);
    println!("hse06 dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!((e1 - e0).abs() < 1e-4, "{e0} {e1}");
    assert!((x1 - x0).abs() < 1e-4, "{x0} {x1}");
}

#[test]
fn the_float32_fitted_pbe0_energy_of_an_h2_crystal_follows_the_float64_one() {
    let mut p32 = problem("pbe0", Some(FEW), false);
    p32.options.tolerance = 1e-5;
    let (e32, _, _) = run::<f32>(&p32, false, false);
    let (e64, _, _) = run::<f64>(&problem("pbe0", Some(FEW), false), false, false);
    println!("float32 - float64 {:.2e}", e32 - e64);
    // Set per type: float32 reaches about 1e-5 of the energy.
    assert!((e32 - e64).abs() < 1e-4, "{e32} {e64}");
}

#[test]
fn the_fitted_spinor_pbe0_energy_and_forces_of_an_h2_crystal_are_the_collinear_ones() {
    let (e0, x0, d0) = run::<f64>(&problem("pbe0", Some(FEWER), false), true, false);
    let (e1, x1, d1) = run::<f64>(&problem("pbe0", Some(FEWER), true), true, false);
    assert!((e0 - e1).abs() < 1e-7, "{e0} {e1}");
    assert!((x0 - x1).abs() < 1e-7, "{x0} {x1}");
    let (f0, f1) = (d0.unwrap().0, d1.unwrap().0);
    for a in 0..2 {
        for k in 0..3 {
            assert!((f0[a][k] - f1[a][k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
}

#[test]
fn the_localized_fit_of_an_h2_crystal_follows_the_pair_route_and_its_forces_restore_the_bond() {
    let lvl = r#"{"method":"ri-lvl","extra":[[1,1.5]]}"#;
    let (e0, _, _) = run::<f64>(&problem("pbe0", None, false), false, false);
    let (e1, _, d1) = run::<f64>(&problem("pbe0", Some(lvl), false), true, false);
    let f1 = d1.unwrap().0;
    println!("dE {:.2e} F {:.7}", e1 - e0, f1[1][2]);
    assert!((e1 - e0).abs() < 1e-4, "{e0} {e1}");
    // The bond is compressed: the atoms push apart, equal and opposite.
    assert!(f1[1][2] > 0.09 && f1[0][2] < -0.09);
    assert!((f1[0][2] + f1[1][2]).abs() < 1e-9);
}

#[test]
fn the_localized_fit_of_a_spinor_crystal_is_the_collinear_one() {
    let lvl = r#"{"method":"ri-lvl","extra":[[0,1.5]]}"#;
    let (e0, x0, d0) = run::<f64>(&problem("pbe0", Some(lvl), false), true, false);
    let (e1, x1, d1) = run::<f64>(&problem("pbe0", Some(lvl), true), true, false);
    println!("spinor - collinear: dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!((e0 - e1).abs() < 1e-7, "{e0} {e1}");
    assert!((x0 - x1).abs() < 1e-7, "{x0} {x1}");
    let (f0, f1) = (d0.unwrap().0, d1.unwrap().0);
    for a in 0..2 {
        for k in 0..3 {
            assert!((f0[a][k] - f1[a][k]).abs() < 1e-7, "{f0:?} {f1:?}");
        }
    }
}

#[test]
fn the_fit_on_a_k_mesh_follows_the_pair_route() {
    // The 2x1x1 mesh is sampled by Bloch auxiliary functions per wave vector `k - k'` (no
    // supercell): the fitted energy follows the pair route on the mesh (energy only).
    const MESH: &str = r#"{"method":"ri-v","extra":[[0,1.5],[1,1.5]]}"#;
    let mut pair = problem("pbe0", None, false);
    let mut fitted = problem("pbe0", Some(MESH), false);
    pair.options.mesh = [2, 1, 1];
    fitted.options.mesh = [2, 1, 1];
    let (e0, x0, _) = run::<f64>(&pair, false, false);
    let (e1, x1, _) = run::<f64>(&fitted, false, false);
    println!("mesh 2x1x1 dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!((e1 - e0).abs() < 1e-3, "{e0} {e1}");
    assert!((x1 - x0).abs() < 1e-3, "{x0} {x1}");
}

#[test]
fn the_fit_on_a_k_mesh_equals_the_fit_of_its_supercell() {
    // The 3x1x1 mesh has complex wave vectors (a third of a reciprocal vector): the Bloch fit on
    // the mesh and the fit of the folded Gamma supercell are the same sum of the same pair
    // densities, to the error of the fit (here the same auxiliary set per atom).
    const MESH: &str = r#"{"method":"ri-v","extra":[[0,1.5],[1,1.5]]}"#;
    let mut bloch = problem("pbe0", Some(MESH), false);
    bloch.options.mesh = [3, 1, 1];
    let mut folded = bloch.clone();
    folded.options.fold_mesh = true;
    let (e0, x0, _) = run::<f64>(&bloch, false, false);
    let (e1, x1, _) = run::<f64>(&folded, false, false);
    println!(
        "mesh 3x1x1 bloch vs folded dE {:.2e} dEx {:.2e}",
        e0 - e1,
        x0 - x1
    );
    assert!((e0 - e1).abs() < 2e-5, "{e0} {e1}");
    assert!((x0 - x1).abs() < 2e-5, "{x0} {x1}");
}

/// The H2 crystal in a 4 Bohr cube (a smaller cell keeps the mesh tests short).
fn small_cell(mut problem: Problem) -> Problem {
    for p in problem.positions.iter_mut() {
        *p = p.map(|v| v * 0.8);
    }
    problem.cell = problem.cell.map(|row| row.map(|v| v * 0.8));
    problem
}

#[test]
fn the_fit_on_a_k_mesh_has_the_forces_and_stress_of_its_supercell() {
    // The forces and the stress of the Bloch fit on the 2x1x1 mesh (one fit for the energy, the
    // forces and the stress) are those of the same fit of the folded Gamma supercell, on its
    // symmetry wedge, to the error of the fit.
    const MESH: &str = r#"{"method":"ri-v","extra":[[0,1.5]]}"#;
    let mut bloch = small_cell(problem("pbe0", Some(MESH), false));
    bloch.options.mesh = [2, 1, 1];
    // Both sweeps on their symmetry wedge (the mesh of two points has no point to reduce).
    bloch.options.symmetry = true;
    let mut folded = bloch.clone();
    folded.options.fold_mesh = true;
    let (e0, _, d0) = run::<f64>(&bloch, true, true);
    let (e1, _, d1) = run::<f64>(&folded, true, true);
    let (f0, s0) = d0.map(|d| (d.0, d.1.unwrap())).unwrap();
    let (f1, s1) = d1.map(|d| (d.0, d.1.unwrap())).unwrap();
    println!(
        "mesh 2x1x1 bloch vs folded dE {:.2e} dFz {:.2e}",
        e0 - e1,
        f0[1][2] - f1[1][2]
    );
    assert!((e0 - e1).abs() < 2e-5, "{e0} {e1}");
    // The bond is along z: equal and opposite forces along z only.
    for f in &f0 {
        assert!(f[0].abs() < 1e-9 && f[1].abs() < 1e-9, "{f0:?}");
    }
    assert!((f0[0][2] + f0[1][2]).abs() < 1e-9, "{f0:?}");
    assert!((f0[1][2] - f1[1][2]).abs() < 5e-6, "{f0:?} {f1:?}");
    for i in 0..3 {
        for j in 0..3 {
            assert!((s0[i][j] - s1[i][j]).abs() < 2e-6, "{i}{j} {s0:?} {s1:?}");
        }
    }
    assert!((s0[0][1] - s0[1][0]).abs() < 1e-12);
}

/// The fit on the irreducible points of a mesh against the fit on every point.
fn irreducible_mesh_is_the_whole_one(fit: &str) {
    let mut whole = small_cell(problem("pbe0", Some(fit), false));
    whole.options.mesh = [3, 1, 1];
    let mut wedge = whole.clone();
    wedge.options.symmetry = true;
    let (e0, x0, _) = run::<f64>(&whole, false, false);
    let (e1, x1, _) = run::<f64>(&wedge, false, false);
    println!("irreducible mesh dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!(
        (e1 - e0).abs() < 1e-9 && (x1 - x0).abs() < 1e-9,
        "{e0} {e1}"
    );
}

#[test]
fn the_fit_on_the_irreducible_points_of_a_k_mesh_is_the_fit_on_all_of_them() {
    irreducible_mesh_is_the_whole_one(r#"{"method":"ri-v","extra":[[0,1.5]]}"#);
}

#[test]
fn the_localized_fit_on_the_irreducible_points_of_a_k_mesh_is_the_fit_on_all_of_them() {
    irreducible_mesh_is_the_whole_one(r#"{"method":"ri-lvl","extra":[[0,1.5]]}"#);
}

#[test]
fn the_spinor_fit_on_a_k_mesh_is_the_collinear_one_for_a_closed_shell() {
    // Without spin-orbit coupling a closed-shell spinor state is the collinear one: the Bloch
    // fit on the mesh gives the same energy and forces for both solves.
    const MESH: &str = r#"{"method":"ri-v","extra":[[0,1.5]]}"#;
    let mut collinear = small_cell(problem("pbe0", Some(MESH), false));
    collinear.options.mesh = [2, 1, 1];
    let mut spinor = collinear.clone();
    spinor.options.spinor = true;
    let (e0, _, d0) = run::<f64>(&collinear, true, false);
    let (e1, _, d1) = run::<f64>(&spinor, true, false);
    let (f0, f1) = (d0.unwrap().0, d1.unwrap().0);
    println!(
        "mesh 2x1x1 spinor vs collinear dE {:.2e} dFz {:.2e}",
        e1 - e0,
        f1[1][2] - f0[1][2]
    );
    assert!((e1 - e0).abs() < 1e-7, "{e0} {e1}");
    assert!((f1[1][2] - f0[1][2]).abs() < 1e-7, "{f0:?} {f1:?}");
    assert!((f1[0][2] + f1[1][2]).abs() < 1e-9, "{f1:?}");
}

#[test]
fn the_fit_on_a_shifted_k_mesh_follows_the_pair_route() {
    // A mesh shifted by half a step has no Gamma point: its wave vectors `k - k'` are the
    // Gamma-centered ones, sampled by the same Bloch fit, and the energy follows the pair route
    // on the same mesh.
    const MESH: &str = r#"{"method":"ri-v","extra":[[0,1.5],[1,1.5]]}"#;
    let mut pair = problem("pbe0", None, false);
    let mut fitted = problem("pbe0", Some(MESH), false);
    for p in [&mut pair, &mut fitted] {
        p.options.mesh = [2, 1, 1];
        p.options.shifted = [true, false, false];
    }
    let (e0, x0, _) = run::<f64>(&pair, false, false);
    let (e1, x1, d1) = run::<f64>(&fitted, true, false);
    println!("shifted mesh 2x1x1 dE {:.2e} dEx {:.2e}", e1 - e0, x1 - x0);
    assert!((e1 - e0).abs() < 1e-3, "{e0} {e1}");
    assert!((x1 - x0).abs() < 1e-3, "{x0} {x1}");
    let f = d1.unwrap().0;
    assert!((f[0][2] + f[1][2]).abs() < 1e-9, "{f:?}");
    // The force of the shifted mesh is that of the same crystal on the Gamma-centered one to the
    // sampling of the cell: the atoms push apart with about 0.07 Ha/Bohr.
    assert!(f[1][2] > 0.05 && f[1][2] < 0.1, "{f:?}");
}

#[test]
fn a_shifted_k_mesh_takes_pair_route_forces_and_cannot_be_folded() {
    // The pair route samples a shifted mesh, forces included. Folding it into a Gamma-centered
    // supercell raises: it does not return the force of a folded cell.
    let mut pair = problem("pbe0", None, false);
    pair.options.mesh = [2, 1, 1];
    pair.options.shifted = [true, false, false];
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let (_, derived) = solve_with_forces::<f64>(&ctx, &pair, true, false).unwrap();
    let forces = derived.unwrap().0;
    let total: f64 = (0..3)
        .map(|k| forces.iter().map(|f| f[k]).sum::<f64>().abs())
        .fold(0., f64::max);
    assert!(total < 1e-5, "{forces:?}");
    pair.options.fold_mesh = true;
    let error = solve_with_forces::<f64>(&ctx, &pair, true, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("Gamma-centered supercell"), "{error}");
}

const LVL_MESH: &str = r#"{"method":"ri-lvl","extra":[[0,1.5],[1,1.5]]}"#;

#[test]
fn the_localized_fit_on_a_k_mesh_follows_the_pair_route_and_its_forces_restore_the_bond() {
    // The 2x1x1 mesh sampled by the localized fit (Bloch auxiliary functions per wave vector, the
    // fit of every pair of atoms local): the energy follows the pair route on the mesh and the
    // forces of the same fit push the stretched bond back.
    let mut pair = problem("pbe0", None, false);
    let mut fitted = problem("pbe0", Some(LVL_MESH), false);
    pair.options.mesh = [2, 1, 1];
    fitted.options.mesh = [2, 1, 1];
    let (e0, x0, _) = run::<f64>(&pair, false, false);
    let (e1, x1, d1) = run::<f64>(&fitted, true, false);
    let f = d1.unwrap().0;
    println!(
        "localized mesh 2x1x1 dE {:.2e} dEx {:.2e} F {:.7}",
        e1 - e0,
        x1 - x0,
        f[1][2]
    );
    assert!((e1 - e0).abs() < 1e-3, "{e0} {e1}");
    assert!((x1 - x0).abs() < 1e-3, "{x0} {x1}");
    assert!(f[1][2] > 0.05 && f[1][2] < 0.1, "{f:?}");
    assert!((f[0][2] + f[1][2]).abs() < 1e-9, "{f:?}");
}

#[test]
fn the_spinor_localized_fit_on_a_k_mesh_is_the_collinear_one_for_a_closed_shell() {
    let mut collinear = small_cell(problem("pbe0", Some(LVL_MESH), false));
    collinear.options.mesh = [2, 1, 1];
    let mut spinor = collinear.clone();
    spinor.options.spinor = true;
    let (e0, _, d0) = run::<f64>(&collinear, true, false);
    let (e1, _, d1) = run::<f64>(&spinor, true, false);
    let (f0, f1) = (d0.unwrap().0, d1.unwrap().0);
    println!(
        "localized mesh 2x1x1 spinor vs collinear dE {:.2e} dFz {:.2e}",
        e1 - e0,
        f1[1][2] - f0[1][2]
    );
    assert!((e1 - e0).abs() < 1e-7, "{e0} {e1}");
    assert!((f1[1][2] - f0[1][2]).abs() < 1e-7, "{f0:?} {f1:?}");
}

#[test]
fn the_localized_fit_on_a_shifted_k_mesh_follows_the_pair_route() {
    let mut pair = problem("pbe0", None, false);
    let mut fitted = problem("pbe0", Some(LVL_MESH), false);
    for p in [&mut pair, &mut fitted] {
        p.options.mesh = [2, 1, 1];
        p.options.shifted = [true, false, false];
    }
    let (e0, _, _) = run::<f64>(&pair, false, false);
    let (e1, _, d1) = run::<f64>(&fitted, true, false);
    let f = d1.unwrap().0;
    println!("localized shifted mesh dE {:.2e} F {:.7}", e1 - e0, f[1][2]);
    assert!((e1 - e0).abs() < 1e-3, "{e0} {e1}");
    assert!(f[1][2] > 0.05 && f[1][2] < 0.1, "{f:?}");
}

#[test]
fn a_density_fit_of_a_pure_functional_crystal_is_refused() {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let error = solve_with_forces::<f64>(&ctx, &problem("pbe", Some(FEW), false), false, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fits the exact exchange"), "{error}");
}
