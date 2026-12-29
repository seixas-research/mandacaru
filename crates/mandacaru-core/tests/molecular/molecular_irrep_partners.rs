//! The spin-adapted response applied by irrep finds every partner of a degenerate level: the
//! lowest roots of a small request are those of a request that spans every transition.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::excitations::{excitations, Approximation, Request, Spin};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn compare(approximation: Approximation, spin: Spin) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![18],
        vec![[7., 7., 7.]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar"}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [9, 9], false, &options).unwrap();
    assert!(state.converged);
    let run = |roots: usize| {
        let mut request = Request::new(roots);
        request.approximation = approximation;
        request.spin = Some(spin);
        request.tolerance = 1e-9;
        request.max_iterations = 400;
        excitations(&integrals, &state, &request).unwrap()
    };
    let every = run(40);
    for roots in 1..=12 {
        let found = run(roots);
        assert!(found.symmetry.blocked, "{}", found.symmetry.summary());
        assert!(found.energies.len() >= roots);
        for (k, (a, b)) in found.energies.iter().zip(&every.energies).enumerate() {
            assert!(
                (a - b).abs() < 1e-7,
                "{approximation:?} {roots} roots: root {k} is {a}, not {b} ({:?})",
                &every.energies[..found.energies.len()]
            );
        }
    }
    println!(
        "Ar {approximation:?}: {}; lowest {:?}",
        every.symmetry.summary(),
        &every.energies[..12]
    );
}

#[test]
fn argon_singlets_by_irrep_keep_every_partner_in_the_tamm_dancoff_search() {
    compare(Approximation::TammDancoff, Spin::Singlet);
}

#[test]
fn argon_triplets_by_irrep_keep_every_partner_in_the_casida_search() {
    compare(Approximation::Casida, Spin::Triplet);
}
