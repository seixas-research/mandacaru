//! Linear-response excitations of the all-electron numerical-orbital basis (`NAO-AE`): the Fock
//! matrices are those of the atom-centered SCF (the reference is stationary) and the Hartree and
//! semilocal kernels are the second derivative of its energy on the same grid.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{
    excitations::excitations, excitations::Approximation, excitations::Request, excitations::Spin,
    MolecularIntegrals, ScfOptions,
};

fn hydrogen(ctx: &Context, spacing: f64) -> MolecularIntegrals {
    hydrogen_with(ctx, spacing, false)
}

/// H2 in a box; `coarse` takes the coarse radial table and the lowest integration level the
/// short-range exchange of the hybrid tests can afford.
fn hydrogen_with(ctx: &Context, spacing: f64, coarse: bool) -> MolecularIntegrals {
    let (points, level) = if coarse { (600, 0) } else { (2000, 1) };
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[7., 7., 6.3], [7., 7., 7.7]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":{points},"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level}}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

fn singlets(functional: &str, spacing: f64) -> Vec<f64> {
    singlets_in(functional, spacing, false)
}

fn singlets_in(functional: &str, spacing: f64, coarse: bool) -> Vec<f64> {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = hydrogen_with(&ctx, spacing, coarse);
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
    // The coarse radial table and integration level keep the screened exchange of the SCF and of
    // the response well inside the per-test limit; the sign of the shift does not depend on them.
    let lda = singlets_in("lda", 0.47, true)[0];
    let hse = singlets_in("hse06", 0.47, true)[0];
    assert!(hse > lda, "{lda} {hse}");
}

/// The degenerate pi pairs of a linear molecule are turned into the frame of the Abelian subgroup,
/// so every root carries an irrep: the dipole-allowed roots are ungerade and the dark ones gerade
/// (the molecule has a center of inversion).
#[test]
fn the_roots_of_a_linear_molecule_carry_irreps_with_the_parity_of_their_intensity() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = hydrogen(&ctx, 0.6);
    let state = integrals
        .kohn_sham(
            "lda",
            [1, 1],
            false,
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let mut request = Request::new(6);
    request.approximation = Approximation::Casida;
    request.spin = Some(Spin::Singlet);
    request.tolerance = 1e-8;
    let found = excitations(&integrals, &state, &request).unwrap();
    let labels = &found.symmetry.labels;
    assert_eq!(labels.len(), found.energies.len(), "{:?}", found.symmetry);
    let mut bright = 0;
    for (label, f) in labels.iter().zip(&found.oscillator_strengths) {
        if *f > 1e-3 {
            assert!(label.ends_with('u'), "{label} f = {f}");
            bright += 1;
        } else if *f < 1e-8 {
            assert!(label.ends_with('g'), "{label} f = {f}");
        }
    }
    assert!(bright >= 2, "{labels:?} {:?}", found.oscillator_strengths);
}

/// The first roots of a Casida request, restricted (`spin` set) or unrestricted (`None`).
fn poles(functional: &str, spacing: f64, unrestricted: bool, spin: Option<Spin>) -> Vec<f64> {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // a meta-GGA's transition densities take the finer rule: the coarsest one keeps it affordable
    let integrals = hydrogen_with(&ctx, spacing, functional == "r2scan");
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham(functional, [1, 1], unrestricted, &options)
        .unwrap();
    assert!(state.converged);
    let mut request = Request::new(4);
    request.approximation = Approximation::Casida;
    request.spin = spin;
    request.tolerance = 1e-8;
    excitations(&integrals, &state, &request).unwrap().energies
}

/// The kernel is the second derivative of the engine's own energy, so the poles read no
/// uniform grid: a coarse and a finer `grid_spacing` give the same roots.
#[test]
fn the_response_poles_do_not_depend_on_the_grid_spacing() {
    let coarse = poles("pbe", 0.6, false, Some(Spin::Singlet))[0];
    let fine = poles("pbe", 0.4, false, Some(Spin::Singlet))[0];
    assert!((coarse - fine).abs() * 27.211386 < 1e-3, "{coarse} {fine}");
}

/// The rVV10 nonlocal correlation's kernel is the second derivative of its pair-sum energy on the
/// coarse atom-centered rule the SCF sums it on, so the pole of `pbe+rvv10` does not move with the
/// uniform grid spacing (it moved by 0.15 eV between 0.45 and 0.30 before the kernel was exact).
#[test]
fn the_rvv10_pole_does_not_depend_on_the_grid_spacing() {
    let coarse = singlets_in("pbe+rvv10", 0.6, true)[0];
    let fine = singlets_in("pbe+rvv10", 0.4, true)[0];
    assert!((coarse - fine).abs() * 27.211386 < 1e-3, "{coarse} {fine}");
}

/// The lowest spin-conserving root of the unrestricted response of a closed shell is its lowest
/// triplet, below the lowest singlet: the engine's unrestricted kernel is the restricted one.
#[test]
fn the_unrestricted_kernel_reproduces_the_closed_shell_triplet_and_singlet() {
    let triplet = poles("lda", 0.6, false, Some(Spin::Triplet))[0];
    let singlet = poles("lda", 0.6, false, Some(Spin::Singlet))[0];
    let both = poles("lda", 0.6, true, None);
    assert!(
        (both[0] - triplet).abs() < 1e-7 && triplet < singlet,
        "{both:?} {triplet} {singlet}"
    );
    assert!(
        both.iter().any(|e| (e - singlet).abs() < 1e-7),
        "{both:?} {singlet}"
    );
}

/// The meta-GGA kernel (the second derivative in the kinetic density too) is the engine's own as
/// well: the r2SCAN pole does not move with the uniform grid.
#[test]
fn the_meta_gga_pole_does_not_depend_on_the_grid_spacing() {
    let coarse = poles("r2scan", 0.6, false, Some(Spin::Singlet))[0];
    let fine = poles("r2scan", 0.4, false, Some(Spin::Singlet))[0];
    assert!((coarse - fine).abs() * 27.211386 < 1e-3, "{coarse} {fine}");
}

/// A heteronuclear linear molecule (`C_inf_v`, a finite subgroup for the labels): its degenerate
/// pi pairs are turned into the subgroup's frame too, so every root has an irrep, none mixed.
#[test]
fn the_roots_of_a_polar_linear_molecule_carry_subgroup_irreps() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![3, 1],
        vec![[7., 7., 6.2], [7., 7., 7.8]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [2, 2], false, &options).unwrap();
    assert!(state.converged);
    let mut request = Request::new(6);
    request.approximation = Approximation::Casida;
    request.spin = Some(Spin::Singlet);
    request.tolerance = 1e-8;
    let found = excitations(&integrals, &state, &request).unwrap();
    let labels = &found.symmetry.labels;
    assert_eq!(labels.len(), found.energies.len(), "{:?}", found.symmetry);
    assert!(
        labels
            .iter()
            .all(|l| !l.is_empty() && l.as_str() != "mixed"),
        "{:?}",
        found.symmetry
    );
    let first = labels[0].clone();
    assert!(
        labels.iter().any(|l| *l != first),
        "more than one irrep: {labels:?}"
    );
}

/// The unrestricted meta-GGA kernel (both spins' kinetic densities) reproduces the closed-shell
/// triplet.
#[test]
fn the_unrestricted_meta_gga_kernel_reproduces_the_closed_shell_triplet() {
    let triplet = poles("r2scan", 0.6, false, Some(Spin::Triplet))[0];
    let singlet = poles("r2scan", 0.6, false, Some(Spin::Singlet))[0];
    let both = poles("r2scan", 0.6, true, None);
    assert!(
        (both[0] - triplet).abs() < 1e-7 && triplet < singlet,
        "{both:?} {triplet} {singlet}"
    );
}
