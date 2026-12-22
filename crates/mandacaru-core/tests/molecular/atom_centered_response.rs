//! Linear-response excitations of the all-electron numerical-orbital basis (`NAO-AE`): the Fock
//! matrices are those of the atom-centered SCF (the reference is stationary) and the kernels are
//! read on the uniform grid from the converged density.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{
    excitations::excitations, excitations::Approximation, excitations::Request, excitations::Spin,
    MolecularIntegrals, ScfOptions,
};

fn hydrogen(ctx: &Context, spacing: f64) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[7., 7., 6.3], [7., 7., 7.7]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","tier":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1}"#;
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None).unwrap()
}

fn singlets(functional: &str, spacing: f64) -> Vec<f64> {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = hydrogen(&ctx, spacing);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham(functional, [1, 1], false, &options)
        .unwrap();
    assert!(state.converged);
    let mut request = Request::new(3);
    request.approximation = Approximation::Casida;
    request.spin = Some(Spin::Singlet);
    request.tolerance = 1e-8;
    let found = excitations(&integrals, &state, &request).unwrap();
    println!("{functional} spacing {spacing}: {:?}", found.energies);
    found.energies
}

#[test]
fn the_first_singlet_of_hydrogen_lda_is_in_the_sigma_u_window() {
    let e = singlets("lda", 0.47);
    let ev = e[0] * 27.211386;
    assert!(ev > 11. && ev < 16., "{ev}");
}

#[test]
fn a_global_hybrid_raises_the_first_singlet() {
    let lda = singlets("lda", 0.47)[0];
    let pbe0 = singlets("pbe0", 0.47)[0];
    assert!(pbe0 > lda, "{lda} {pbe0}");
}

#[test]
fn a_range_separated_hybrid_raises_the_first_singlet() {
    let lda = singlets("lda", 0.47)[0];
    let hse = singlets("hse06", 0.47)[0];
    assert!(hse > lda, "{lda} {hse}");
}
