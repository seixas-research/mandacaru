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
    let (e0, x0, d0) = run::<f64>(&problem("pbe0", Some(FEW), false), true, false);
    let (e1, x1, d1) = run::<f64>(&problem("pbe0", Some(FEW), true), true, false);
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
fn a_localized_fit_of_a_spinor_crystal_is_refused_not_wrong() {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let lvl = r#"{"method":"ri-lvl","extra":[[0,1.5]]}"#;
    let error = solve_with_forces::<f64>(&ctx, &problem("pbe0", Some(lvl), true), false, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("spinor"), "{error}");
}

#[test]
fn a_density_fit_of_a_pure_functional_crystal_is_refused() {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let error = solve_with_forces::<f64>(&ctx, &problem("pbe", Some(FEW), false), false, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fits the exact exchange"), "{error}");
}
