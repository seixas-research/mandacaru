//! DFT+U on the screened hybrid of the spinor all-electron crystal, with forces and stress: without
//! spin-orbit coupling and magnetism the nonmagnetic spinor crystal is the restricted one, with
//! the same `+U` energy, forces and stress (the hybrid's exact exchange and the Loewdin shells of
//! the correction both act on the two-component bands); the correction moves the forces.
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{run, Problem},
    Options,
};

const SPEC: &str = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":150,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;

/// The helium hydride cation along z (two electrons: the hydrogen shell's occupation changes with
/// the bond, which a homonuclear bond's symmetry forbids).
fn hydride(bond: f64, spinor: bool, u: Option<&str>) -> Problem {
    let c = 2.5;
    Problem {
        numbers: vec![2, 1],
        ghosts: vec![],
        positions: vec![[c, c, c - bond / 2.], [c, c, c + bond / 2.]],
        cell: [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        spec: SPEC.to_string(),
        options: Options {
            functional: "hse06".into(),
            tolerance: 1e-8,
            max_iterations: 100,
            charge: 1.,
            spinor,
            hubbard: u.map(|text| Request::parse(text).unwrap()),
            ..Default::default()
        },
    }
}

#[test]
fn a_spinor_hse06_hubbard_crystal_has_the_restricted_energy_forces_and_stress() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let u = Some(r#"{"H": {"l": "s", "U": 4.0}}"#);
    let started = std::time::Instant::now();
    let (a, da) = run::<f64>(&ctx, &hydride(1.6, true, u), true, true).unwrap();
    println!(
        "spinor solve with forces and stress: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let (b, db) = run::<f64>(&ctx, &hydride(1.6, false, u), true, true).unwrap();
    println!("two solves: {:.1} s", started.elapsed().as_secs_f64());
    let (da, db) = (da.unwrap(), db.unwrap());
    println!(
        "E spinor {:.10} restricted {:.10}; E_U {:.8} {:.8}\nforces {:?} {:?}\nstress {:?} {:?}",
        a.energy,
        b.energy,
        a.hubbard_energy,
        b.hubbard_energy,
        da.forces,
        db.forces,
        da.stress,
        db.stress
    );
    assert!(a.converged && b.converged && a.hubbard_energy > 1e-3);
    assert!((a.energy - b.energy).abs() < 1e-6);
    assert!((a.hubbard_energy - b.hubbard_energy).abs() < 1e-6);
    for (x, y) in da.forces.iter().zip(&db.forces) {
        for k in 0..3 {
            assert!(
                (x[k] - y[k]).abs() < 1e-6,
                "{:?} {:?}",
                da.forces,
                db.forces
            );
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            assert!((da.stress[i][j] - db.stress[i][j]).abs() < 1e-7);
        }
    }
}
