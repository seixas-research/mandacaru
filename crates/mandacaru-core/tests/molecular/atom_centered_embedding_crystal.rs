//! The analytic force of a projection-embedded `NAO-AE` crystal at Gamma: a stretched hydrogen
//! molecule (the active subsystem) next to a helium atom (the environment) is pulled together,
//! with Hubbard `U` and rVV10 environments too, and with every atom active the force and stress
//! are those of the Hartree-Fock crystal.
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{quantum_forces, Problem},
    Options,
};
use mandacaru_molecular::embedding::EmbeddingSpec;

fn crystal(numbers: Vec<u8>, positions: Vec<[f64; 3]>, cell: [f64; 3]) -> Problem {
    Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell: [[cell[0], 0., 0.], [0., cell[1], 0.], [0., 0., cell[2]]],
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":30,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.to_string(),
        options: Options {
            tolerance: 1e-8,
            ..Default::default()
        },
    }
}

fn stretched_in_helium() -> Problem {
    crystal(
        vec![1, 1, 2],
        vec![[2.45, 2.45, 0.75], [2.45, 2.45, 2.85], [2.45, 2.45, 5.4]],
        [4.9, 4.9, 7.2],
    )
}

fn spec(xc: &str, localization: &str) -> EmbeddingSpec {
    EmbeddingSpec::parse(&format!(
        r#"{{"active_atoms": [0, 1], "xc": "{xc}", "localization": "{localization}"}}"#
    ))
    .unwrap()
}

/// The stretched bond is pulled together and the cell feels no net force along it.
fn restores_the_bond(forces: &[[f64; 3]], net: f64) {
    assert!(forces[0][2] > 0.05 && forces[1][2] < -0.05, "{forces:?}");
    let total: f64 = forces.iter().map(|f| f[2]).sum();
    assert!(total.abs() < net, "{total}");
}

fn embedded(ctx: &Context, problem: &Problem, spec: &EmbeddingSpec) -> (Vec<[f64; 3]>, f64) {
    let (forces, _, energy, _) = quantum_forces::<f64>(
        ctx,
        problem,
        (&[0], &[1]),
        (&[0.], &[0.]),
        None,
        false,
        Some(spec),
    )
    .unwrap();
    (forces, energy)
}

#[test]
fn an_embedded_force_restores_the_stretched_bond() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (forces, _) = embedded(&ctx, &stretched_in_helium(), &spec("lda", "pipek-mezey"));
    restores_the_bond(&forces, 1e-3);
}

#[test]
fn a_float32_embedded_force_restores_the_stretched_bond() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = stretched_in_helium();
    problem.options.tolerance = 1e-5;
    let (forces, _, _, _) = quantum_forces::<f32>(
        &ctx,
        &problem,
        (&[0], &[1]),
        (&[0.], &[0.]),
        None,
        false,
        Some(&spec("lda", "spade")),
    )
    .unwrap();
    restores_the_bond(&forces, 5e-3);
}

#[test]
fn an_embedded_force_with_hubbard_u_restores_the_stretched_bond() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // The stretched molecule is the environment (helium is active), so that the +U sits on
    // partly filled shells.
    let environment = EmbeddingSpec::parse(r#"{"active_atoms": [2], "xc": "lda"}"#).unwrap();
    let mut problem = stretched_in_helium();
    let (_, plain) = embedded(&ctx, &problem, &environment);
    problem.options.hubbard = Some(Request::parse(r#"{"H": {"l": "s", "U": 4.0}}"#).unwrap());
    let (forces, energy) = embedded(&ctx, &problem, &environment);
    assert!(energy > plain + 4e-3, "{energy} {plain}");
    restores_the_bond(&forces, 1e-3);
}

#[test]
fn an_embedded_force_with_rvv10_pushes_a_compressed_helium_pair_apart() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // Two atoms and a short reach of the pair sum keep the test small.
    let mut problem = crystal(
        vec![2, 2],
        vec![[2.45, 2.45, 1.9], [2.45, 2.45, 4.35]],
        [4.9, 4.9, 7.9],
    );
    problem.options.nonlocal_reach = 1.0;
    let spec = EmbeddingSpec::parse(r#"{"active_atoms": [0], "xc": "pbe+rvv10"}"#).unwrap();
    let (forces, _, _, _) = quantum_forces::<f64>(
        &ctx,
        &problem,
        (&[0], &[]),
        (&[], &[]),
        None,
        false,
        Some(&spec),
    )
    .unwrap();
    assert!(forces[0][2] < -0.02 && forces[1][2] > 0.02, "{forces:?}");
    assert!((forces[0][2] + forces[1][2]).abs() < 1e-3);
}

#[test]
fn with_every_atom_active_the_embedded_force_and_stress_are_the_plain_ones() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = crystal(vec![1, 1], vec![[2., 2., 1.4], [2., 2., 2.6]], [4., 4., 4.]);
    let run = |spec: Option<&EmbeddingSpec>| {
        quantum_forces::<f64>(
            &ctx,
            &problem,
            (&[0], &[1]),
            (&[0.], &[0.]),
            None,
            true,
            spec,
        )
        .unwrap()
    };
    let plain = run(None);
    let all = run(Some(&spec("lda", "pipek-mezey")));
    assert!((plain.2 - all.2).abs() < 1e-6, "{} {}", plain.2, all.2);
    let (plain_stress, all_stress) = (plain.1.unwrap(), all.1.unwrap());
    for k in 0..3 {
        for a in 0..2 {
            assert!((plain.0[a][k] - all.0[a][k]).abs() < 1e-5, "{a} {k}");
        }
        for j in 0..3 {
            assert!((plain_stress[k][j] - all_stress[k][j]).abs() < 1e-6);
        }
    }
    // The compressed bond is pushed apart.
    assert!(plain.0[1][2] > 0.05 && plain.0[0][2] < -0.05);
}
