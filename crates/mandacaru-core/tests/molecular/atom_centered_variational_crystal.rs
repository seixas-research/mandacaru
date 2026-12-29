//! The analytic force of a variational density on a `NAO-AE` crystal at Gamma: the relaxed
//! densities of the Hartree-Fock determinant (the frozen occupied orbital, an empty active
//! virtual) have the force of the Hartree-Fock crystal itself.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{quantum_forces, run, Problem},
    Options,
};

fn h2_cell(z: f64) -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2., 2., 2. - z / 2.], [2., 2., 2. + z / 2.]],
        cell: [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]],
        spec: r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":200,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.to_string(),
        options: Options {
            functional: "hf".into(),
            tolerance: 1e-6,
            ..Default::default()
        },
    }
}

#[test]
fn the_relaxed_hartree_fock_determinant_has_the_force_of_the_hartree_fock_crystal() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = h2_cell(1.2);
    let (scf, hf) = run::<f64>(&ctx, &problem, true, true).unwrap();
    let hf = hf.unwrap();
    let (hf, hf_stress) = (hf.forces, hf.stress);
    let (forces, stress, energy, stationarity) = quantum_forces::<f64>(
        &ctx,
        &problem,
        (&[0], &[1]),
        (&[0.], &[0.]),
        None,
        true,
        None,
    )
    .unwrap();
    let stress = stress.unwrap();
    println!(
        "hf {hf:?} variational {forces:?} energy {energy} scf {} s {stationarity}",
        scf.energy
    );
    assert!((energy - scf.energy).abs() < 1e-6);
    for a in 0..2 {
        for k in 0..3 {
            assert!((forces[a][k] - hf[a][k]).abs() < 1e-5, "{a} {k}");
        }
    }
    // The stress of the relaxed determinant is the stress of the Hartree-Fock crystal: the
    // sweeps of the passes, the Ewald structure terms of the forms, the nuclear repulsion and the
    // strain derivative of the Madelung constant of the reference energy.
    println!("hf stress {hf_stress:?} variational {stress:?}");
    for i in 0..3 {
        for j in 0..3 {
            assert!((stress[i][j] - hf_stress[i][j]).abs() < 1e-6, "{i} {j}");
        }
    }
    // The compressed bond is pushed apart: the upper atom feels a positive force along z.
    assert!(forces[1][2] > 0.05 && (forces[0][2] + forces[1][2]).abs() < 1e-6);
}
