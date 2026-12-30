//! DFT+U on the all-electron numerical-orbital basis (`NAO`): the correlated shell is the
//! Loewdin-orthonormalized valence radial function of the channel (the outermost occupied shell of
//! that angular momentum, Br `p` is 4p). The on-site energy is never
//! negative, so the minimum of the energy with `U` is not below the one without it (the 1s shell of
//! a hydrogen molecule); the nuclear gradient of a `+U` run is the derivative of the energy.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_models::hubbard_request::Request;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn dihydrogen(ctx: &Context, request: Option<&str>) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[6., 6., 5.3], [6., 6., 6.7]],
        [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let integrals = MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None).unwrap();
    match request {
        Some(text) => integrals
            .with_atomic_hubbard(&Request::parse(text).unwrap())
            .unwrap(),
        None => integrals,
    }
}

fn run(integrals: &MolecularIntegrals) -> (f64, f64, f64) {
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [1, 1], true, &options).unwrap();
    assert!(state.converged);
    let trace = state
        .hubbard
        .as_ref()
        .map_or(0., |h| h[0].trace.iter().sum());
    (
        state.electronic_energy,
        state.hubbard_energy.unwrap_or(0.),
        trace,
    )
}

#[test]
fn the_hubbard_term_of_a_hydrogen_molecule_is_positive_and_does_not_lower_the_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (plain, _, _) = run(&dihydrogen(&ctx, None));
    let with = dihydrogen(&ctx, Some(r#"{"H": {"l": "s", "U": 4.0}}"#));
    let (with_u, e_u, trace) = run(&with);
    println!("plain {plain:.8} with U {with_u:.8} E_U {e_u:.6} s electrons {trace:.4}");
    assert!(
        e_u > 1e-3,
        "the on-site energy of a partly filled shell is positive: {e_u}"
    );
    assert!(with_u > plain, "{with_u} must lie above {plain}");
    assert!(trace > 0.2 && trace < 2.0);
}

fn dihydrogen_at(ctx: &Context, z: [f64; 2], request: &str) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[6., 6., z[0]], [6., 6., z[1]]],
        [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(request).unwrap())
        .unwrap()
}

/// The analytic gradient of the second hydrogen along the bond and its central differences at
/// the steps given.
fn gradient_and_differences(request: &str, steps: &[f64]) -> (f64, Vec<f64>) {
    open_gradient_and_differences(request, steps, [1, 1], true)
}

/// The same for a given electron count and spin treatment (an unrestricted open shell).
fn open_gradient_and_differences(
    request: &str,
    steps: &[f64],
    electrons: [usize; 2],
    unrestricted: bool,
) -> (f64, Vec<f64>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let energy = |z1: f64| {
        let integrals = dihydrogen_at(&ctx, [5.3, z1], request);
        let state = integrals
            .kohn_sham("lda", electrons, unrestricted, &options)
            .unwrap();
        state.electronic_energy + integrals.nuclear
    };
    let integrals = dihydrogen_at(&ctx, [5.3, 6.7], request);
    let state = integrals
        .kohn_sham("lda", electrons, unrestricted, &options)
        .unwrap();
    let gradient = integrals.gradient(&state).unwrap();
    let net = gradient.total.as_slice()[2] + gradient.total.as_slice()[5];
    assert!(net.abs() < 1e-5, "the pair has no net force: {net}");
    let differences = steps
        .iter()
        .map(|h| (energy(6.7 + h) - energy(6.7 - h)) / (2. * h))
        .collect();
    (gradient.total.as_slice()[5], differences)
}

#[test]
fn the_hubbard_term_moves_the_force_of_a_hydrogen_molecule() {
    // The +U term of the 1s shells moves the bond force: it is not the plain one.
    let (analytic, _) = gradient_and_differences(r#"{"H": {"l": "s", "U": 4.0}}"#, &[]);
    let (plain, _) = gradient_and_differences(r#"{"H": {"l": "s", "U": 0.0}}"#, &[]);
    println!("H2 analytic {analytic:.8} plain {plain:.8}");
    assert!(
        (analytic - plain).abs() > 1e-4,
        "{analytic} against {plain}"
    );
}

#[test]
fn the_float32_hubbard_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let request = r#"{"H": {"l": "s", "U": 4.0}}"#;
    let wide = dihydrogen_at(&ctx, [5.3, 6.7], request);
    let narrow = wide.converted::<f32>().unwrap();
    let options = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-12,
        ..Default::default()
    };
    let wide_state = wide.kohn_sham("lda", [1, 1], true, &options).unwrap();
    let narrow_state = narrow.kohn_sham("lda", [1, 1], true, &options).unwrap();
    assert!(wide_state.converged && narrow_state.converged);
    let g64 = wide.gradient(&wide_state).unwrap();
    let g32 = narrow.gradient(&narrow_state).unwrap();
    let (a, b) = (g64.total.as_slice()[5], f64::from(g32.total.as_slice()[5]));
    let net = f64::from(g32.total.as_slice()[2] + g32.total.as_slice()[5]);
    println!(
        "float64 {a:.8} float32 {b:.8}; hubbard energy {:?} {:?}; net {net:e}",
        wide_state.hubbard_energy, narrow_state.hubbard_energy
    );
    assert!((a - b).abs() < 2e-4, "{a} against {b}");
    assert!(net.abs() < 2e-4, "the pair has no net force: {net}");
    assert!(b.abs() > 1e-3, "the bond force is not zero: {b}");
    let u = narrow_state.hubbard_energy.unwrap_or(0.);
    assert!(f64::from(u) > 1e-3, "the on-site energy is positive: {u}");
}

#[test]
fn the_unrestricted_hubbard_gradient_restores_the_bond_of_a_hydrogen_molecule_ion() {
    // H2+ (one electron, unrestricted) compressed to 1.4 Bohr, below its 2.0 Bohr bond: the force
    // pushes the atoms apart (the energy falls as the second hydrogen moves out) with and without
    // the +U term of the 1s shells, which moves it.
    let request = r#"{"H": {"l": "s", "U": 4.0}}"#;
    let (analytic, _) = open_gradient_and_differences(request, &[], [1, 0], true);
    let plain_request = r#"{"H": {"l": "s", "U": 0.0}}"#;
    let (plain, _) = open_gradient_and_differences(plain_request, &[], [1, 0], true);
    println!("H2+ analytic {analytic:.8} plain {plain:.8}");
    assert!(analytic < -0.01 && plain < -0.01, "{analytic} {plain}");
    assert!(
        (analytic - plain).abs() > 1e-4,
        "{analytic} against {plain}"
    );
}

/// Water on the atom-centered grid with `+U` shells of zero `U` on the oxygen 2p and the two
/// hydrogen 1s (the reference of a linear response); the hydrogens are mirror images.
fn water_with_shells(ctx: &Context) -> MolecularIntegrals {
    water_with_u(ctx, 0.0)
}

/// [`water_with_shells`] with the on-site `U` (eV) of the three shells.
fn water_with_u(ctx: &Context, u: f64) -> MolecularIntegrals {
    let (r, half) = (1.8088, 104.52f64.to_radians() / 2.);
    let c = 7.;
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![
            [c, c, c],
            [c + r * half.sin(), c, c + r * half.cos()],
            [c - r * half.sin(), c, c + r * half.cos()],
        ],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let request = format!(r#"{{"O": {{"l": "p", "U": {u}}}, "H": {{"l": "s", "U": {u}}}}}"#);
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(&request).unwrap())
        .unwrap()
}

#[test]
fn the_linear_response_hubbard_u_of_water_is_positive_and_the_hydrogens_are_equivalent() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = water_with_shells(&ctx);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [5, 5], false, &options).unwrap();
    assert!(state.converged);
    let shift = 0.05 / 27.211_386_245_988;
    let response = hubbard_response(&integrals, &state, "lda", &[shift]).unwrap();
    let u = &response.u_matrix;
    println!("symbols {:?}\nu (Ha) {u}", response.symbols);
    assert_eq!(response.symbols, ["O", "H", "H"]);
    for i in 0..3 {
        assert!(
            u[(i, i)].is_finite() && u[(i, i)] > 0. && u[(i, i)] < 2.,
            "the response U of shell {i} is positive and finite: {}",
            u[(i, i)]
        );
    }
    // The mirror swap of the two hydrogens leaves the response unchanged.
    let same = |a: f64, b: f64, what: &str| {
        assert!((a - b).abs() < 1e-4, "{what}: {a} against {b}");
    };
    same(u[(1, 1)], u[(2, 2)], "diagonal");
    same(u[(0, 1)], u[(0, 2)], "oxygen row");
    same(u[(1, 0)], u[(2, 0)], "oxygen column");
    same(u[(1, 2)], u[(2, 1)], "hydrogen pair");
}

#[test]
fn the_float32_linear_response_hubbard_u_of_water_is_positive_and_the_hydrogens_are_equivalent() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = water_with_shells(&ctx).converted::<f32>().unwrap();
    let options = ScfOptions {
        tolerance: 1e-6,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [5, 5], false, &options).unwrap();
    assert!(state.converged);
    let shift = 0.05 / 27.211_386_245_988;
    let response = hubbard_response(&integrals, &state, "lda", &[shift]).unwrap();
    let u = &response.u_matrix;
    println!("float32 u (Ha) {u}");
    for i in 0..3 {
        assert!(
            u[(i, i)].is_finite() && u[(i, i)] > 0. && u[(i, i)] < 2.,
            "the response U of shell {i} is positive and finite: {}",
            u[(i, i)]
        );
    }
    assert!((u[(1, 1)] - u[(2, 2)]).abs() < 5e-3, "hydrogen swap: {u}");
    assert!((u[(0, 1)] - u[(0, 2)]).abs() < 5e-3, "oxygen row: {u}");
}

#[test]
fn the_unrestricted_linear_response_of_closed_shell_water_is_the_restricted_one() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = water_with_shells(&ctx);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let shift = 0.05 / 27.211_386_245_988;
    let closed = integrals.kohn_sham("lda", [5, 5], false, &options).unwrap();
    let open = integrals.kohn_sham("lda", [5, 5], true, &options).unwrap();
    assert!(closed.converged && open.converged);
    let a = hubbard_response(&integrals, &closed, "lda", &[shift]).unwrap();
    let b = hubbard_response(&integrals, &open, "lda", &[shift]).unwrap();
    println!(
        "restricted u {}\nunrestricted charge u {}",
        a.u_charge, b.u_charge
    );
    for i in 0..3 {
        for j in 0..3 {
            let (x, y) = (a.u_charge[(i, j)], b.u_charge[(i, j)]);
            assert!((x - y).abs() < 1e-5, "u[{i},{j}]: {x} against {y}");
        }
    }
}

#[test]
fn the_pbe_response_of_water_with_u_shells_is_positive_and_the_hydrogens_are_equivalent() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = water_with_u(&ctx, 4.0);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals.kohn_sham("pbe", [5, 5], false, &options).unwrap();
    assert!(state.converged);
    let shift = 0.05 / 27.211_386_245_988;
    let response = hubbard_response(&integrals, &state, "pbe", &[shift]).unwrap();
    let u = &response.u_matrix;
    println!("pbe u (Ha) {u}");
    for i in 0..3 {
        assert!(u[(i, i)] > 0. && u[(i, i)] < 2., "U of shell {i}: {u}");
    }
    assert!((u[(1, 1)] - u[(2, 2)]).abs() < 1e-6, "hydrogen swap: {u}");
    assert!((u[(0, 1)] - u[(0, 2)]).abs() < 1e-6, "oxygen row: {u}");
}

#[test]
fn the_unrestricted_response_of_the_water_cation_is_positive_and_the_hydrogens_are_equivalent() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = water_with_shells(&ctx);
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 200,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [5, 4], true, &options).unwrap();
    assert!(state.converged);
    let shift = 0.05 / 27.211_386_245_988;
    let response = hubbard_response(&integrals, &state, "lda", &[shift]).unwrap();
    let u = &response.u_charge;
    println!("cation charge u (Ha) {u}");
    for i in 0..3 {
        assert!(u[(i, i)] > 0. && u[(i, i)] < 2., "U of shell {i}: {u}");
    }
    assert!((u[(1, 1)] - u[(2, 2)]).abs() < 1e-6, "hydrogen swap: {u}");
    assert!((u[(0, 1)] - u[(0, 2)]).abs() < 1e-6, "oxygen row: {u}");
}

/// HBr along z with `U` (eV) on the bromine `p` shell, one function per occupied shell.
fn hydrogen_bromide(ctx: &Context, u: f64) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![35, 1],
        vec![[6., 6., 5.3], [6., 6., 7.5]],
        [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar"}"#;
    let request = format!(r#"{{"Br": {{"l": "p", "U": {u}}}}}"#);
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(&request).unwrap())
        .unwrap()
}

#[test]
fn the_bromine_p_shell_is_the_valence_4p_and_u_widens_the_gap_of_hydrogen_bromide() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let solve = |u: f64| {
        let integrals = hydrogen_bromide(&ctx, u);
        let state = integrals
            .kohn_sham("lda", [18, 18], false, &options)
            .unwrap();
        assert!(state.converged);
        // A restricted report holds the occupations of one spin.
        let electrons: f64 = 2. * state.hubbard.as_ref().unwrap()[0].trace.iter().sum::<f64>();
        let gap = state.energies[0][18] - state.energies[0][17];
        let force = -integrals.gradient(&state).unwrap().total.as_slice()[5];
        (electrons, gap, force)
    };
    let (electrons, gap, force) = solve(0.0);
    let (shifted, wide, pushed) = solve(4.0);
    // float32 takes the same shell (its tolerance is set per type).
    let single = hydrogen_bromide(&ctx, 4.0).converted::<f32>().unwrap();
    let loose = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-5,
        ..Default::default()
    };
    let state = single.kohn_sham("lda", [18, 18], false, &loose).unwrap();
    assert!(state.converged);
    let narrow = 2. * state.hubbard.as_ref().unwrap()[0].trace.iter().sum::<f64>();
    assert!(
        (narrow - shifted).abs() < 1e-3,
        "{narrow} against {shifted}"
    );
    println!("HBr Br p electrons {electrons:.4} {shifted:.4}; gap {gap:.6} {wide:.6}; force on H {force:.6} {pushed:.6}");
    // The filled 2p core would hold 6 electrons exactly; the 4p shell of HBr holds about five.
    assert!(electrons > 4.0 && electrons < 5.7, "{electrons}");
    assert!(wide > gap + 0.005, "{wide} against {gap}");
    // The bond is compressed: the hydrogen is pushed away from the bromine with and without U.
    assert!(force > 0.02 && pushed > 0.02, "{force} {pushed}");
}

#[test]
fn the_d_shell_of_a_lanthanum_atom_is_the_partly_filled_5d_not_the_filled_4d() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![57],
        vec![[7., 7., 7.]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(r#"{"La": {"l": "d", "U": 2.0}}"#).unwrap())
        .unwrap();
    let options = ScfOptions {
        max_iterations: 150,
        tolerance: 1e-6,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham_smeared("lda", [29, 28], true, &options, "fermi-dirac", 0.005)
        .unwrap();
    assert!(state.converged);
    let electrons: f64 = state.hubbard.as_ref().unwrap()[0].trace.iter().sum();
    println!(
        "La d electrons {electrons:.4} E_U {:?}",
        state.hubbard_energy
    );
    assert!(electrons > 0.5 && electrons < 4., "{electrons}");
    assert!(state.hubbard_energy.unwrap() > 1e-3);
}

/// The scalar-relativistic actinium atom is 6d1 7s2: its `f` shell is the empty 5f, which the
/// basis carries for `+U`, not the filled 4f of the core (14 electrons).
#[test]
fn the_f_shell_of_a_scalar_actinium_atom_is_the_empty_5f_not_the_filled_4f() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![89],
        vec![[7., 7., 7.]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":12.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar"}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(r#"{"Ac": {"l": "f", "U": 4.0}}"#).unwrap())
        .unwrap();
    let options = ScfOptions {
        max_iterations: 100,
        tolerance: 1e-6,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham_smeared("lda", [45, 44], true, &options, "fermi-dirac", 0.005)
        .unwrap();
    assert!(state.converged);
    let electrons: f64 = state.hubbard.as_ref().unwrap()[0].trace.iter().sum();
    println!("Ac f electrons {electrons:.2e}");
    assert!(electrons < 0.5, "{electrons}");
}
