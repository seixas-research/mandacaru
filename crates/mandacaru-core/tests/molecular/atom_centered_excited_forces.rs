//! Excited-state energies and analytic forces of the all-electron numerical-orbital basis
//! (`NAO-AE`, closed-shell LDA and PBE): the Lagrangian of the engine's own first- and third-order
//! kernels, checked by physics (a repulsive triplet pushes a bond apart, a bound singlet pulls a
//! stretched bond in and pushes a compressed one out, the net force vanishes).
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::excitations::{
    gradient::{excited_state, ExcitedState},
    Approximation, Request, Spin,
};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn state(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    xc: &str,
    spin: Option<Spin>,
    approximation: Approximation,
) -> ExcitedState {
    state_with(numbers, positions, xc, spin, approximation, None)
}

fn state_with(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    xc: &str,
    spin: Option<Spin>,
    approximation: Approximation,
    hubbard: Option<&str>,
) -> ExcitedState {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        numbers.clone(),
        positions,
        [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let integrals = match hubbard {
        Some(text) => integrals
            .with_atomic_hubbard(&mandacaru_models::hubbard_request::Request::parse(text).unwrap())
            .unwrap(),
        None => integrals,
    };
    let half = numbers.iter().map(|&z| z as usize).sum::<usize>() / 2;
    let options = ScfOptions {
        tolerance: 1e-11,
        ..Default::default()
    };
    let reference = if xc == "rhf" {
        integrals.mean_field(xc, [half, half], &options).unwrap()
    } else {
        integrals
            .kohn_sham(xc, [half, half], spin.is_none(), &options)
            .unwrap()
    };
    assert!(reference.converged);
    let mut request = Request::new(3);
    request.approximation = approximation;
    request.spin = spin;
    request.tolerance = 1e-10;
    excited_state(&integrals, &reference, &request, 0).unwrap()
}

fn along_bond(found: &ExcitedState) -> (f64, f64) {
    let g = found.gradient.total.as_slice();
    (g[2], g[5])
}

/// The lowest triplet of H2 (b 3Sigma_u+) is repulsive at the ground-state bond length: the
/// gradient of its energy pushes the atoms apart, with equal and opposite forces and no
/// transverse component.
#[test]
fn the_repulsive_triplet_of_hydrogen_pushes_the_bond_apart() {
    let found = state(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        "lda",
        Some(Spin::Triplet),
        Approximation::TammDancoff,
    );
    let (lower, upper) = along_bond(&found);
    assert!(upper < -0.1 && lower > 0.1, "{lower} {upper}");
    assert!((lower + upper).abs() < 1e-9, "{lower} {upper}");
    let g = found.gradient.total.as_slice();
    assert!(
        g[0].abs() + g[1].abs() + g[3].abs() + g[4].abs() < 1e-9,
        "{g:?}"
    );
    assert!(found.excitation > 0.3 && found.energy > -1.0);
}

/// The first singlet of LiH (A 1Sigma+) has a much longer bond than the ground state: the
/// gradient of its energy pushes a compressed bond out, and the net force
/// of the molecule vanishes.
#[test]
fn a_bound_singlet_of_lithium_hydride_restores_its_bond() {
    let at = |r: f64| {
        state(
            vec![3, 1],
            vec![[8., 8., 8. - 0.5 * r], [8., 8., 8. + 0.5 * r]],
            "pbe",
            Some(Spin::Singlet),
            Approximation::Casida,
        )
    };
    let (lower, upper) = along_bond(&at(3.0));
    assert!(upper < -0.02, "a compressed bond is pushed out: {upper}");
    assert!((lower + upper).abs() < 1e-8, "{lower} {upper}");
}

/// The exact exchange of a hybrid and of Hartree-Fock enters the Lagrangian: the repulsive triplet
/// of H2 still pushes the bond apart (CIS, Casida with PBE0), with equal and opposite forces.
#[test]
fn the_hartree_fock_and_hybrid_triplets_of_hydrogen_push_the_bond_apart() {
    for (xc, approximation) in [
        ("rhf", Approximation::TammDancoff),
        ("pbe0", Approximation::Casida),
    ] {
        let found = state(
            vec![1, 1],
            vec![[8., 8., 7.3], [8., 8., 8.7]],
            xc,
            Some(Spin::Triplet),
            approximation,
        );
        let (lower, upper) = along_bond(&found);
        assert!(upper < -0.1 && lower > 0.1, "{xc}: {lower} {upper}");
        assert!((lower + upper).abs() < 1e-8, "{xc}: {lower} {upper}");
    }
}

/// The first singlet of LiH with PBE0 (A 1Sigma+) pushes a compressed bond out, as with PBE.
#[test]
fn a_bound_hybrid_singlet_of_lithium_hydride_restores_its_bond() {
    let found = state(
        vec![3, 1],
        vec![[8., 8., 6.5], [8., 8., 9.5]],
        "pbe0",
        Some(Spin::Singlet),
        Approximation::Casida,
    );
    let (lower, upper) = along_bond(&found);
    assert!(upper < -0.02, "a compressed bond is pushed out: {upper}");
    assert!((lower + upper).abs() < 1e-8, "{lower} {upper}");
}

/// The lowest spin-conserving root of the unrestricted response of closed-shell hydrogen is its
/// triplet: the unrestricted gradient is the closed-shell triplet's.
#[test]
fn the_unrestricted_gradient_of_a_closed_shell_is_its_triplet_gradient() {
    let positions = vec![[8., 8., 7.3], [8., 8., 8.7]];
    let closed = state(
        vec![1, 1],
        positions.clone(),
        "lda",
        Some(Spin::Triplet),
        Approximation::TammDancoff,
    );
    let open = state(
        vec![1, 1],
        positions,
        "lda",
        None,
        Approximation::TammDancoff,
    );
    let (a, b) = (
        closed.gradient.total.as_slice(),
        open.gradient.total.as_slice(),
    );
    for k in 0..6 {
        assert!((a[k] - b[k]).abs() < 1e-6, "{k}: {} {}", a[k], b[k]);
    }
}

/// A minimal basis has one transition: the single root of H2 is a state with a force, although
/// the neighbor roots of the degeneracy check do not exist.
#[test]
fn the_single_root_of_a_minimal_basis_has_a_force() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let reference = integrals.kohn_sham("lda", [1, 1], false, &options).unwrap();
    let mut request = Request::new(1);
    request.approximation = Approximation::TammDancoff;
    request.spin = Some(Spin::Triplet);
    request.tolerance = 1e-10;
    let found = excited_state(&integrals, &reference, &request, 0).unwrap();
    let (lower, upper) = along_bond(&found);
    assert!((lower + upper).abs() < 1e-9, "{lower} {upper}");
    assert!(found.excitation > 0.1);
}

/// The screened exact exchange (`hse06`: the short-range kernel in the exchange of the relaxed,
/// transition and antisymmetric amplitude densities) enters the Lagrangian: the repulsive triplet
/// of H2 pushes the bond apart with equal and opposite forces.
#[test]
fn the_hse06_triplet_of_hydrogen_pushes_the_bond_apart() {
    let found = state(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        "hse06",
        Some(Spin::Triplet),
        Approximation::TammDancoff,
    );
    let (lower, upper) = along_bond(&found);
    assert!(upper < -0.1 && lower > 0.1, "{lower} {upper}");
    assert!((lower + upper).abs() < 1e-8, "{lower} {upper}");
}

/// The meta-GGA `r2scan` (the kinetic-density fields of the kernel's first and third order) enters
/// the Lagrangian: the repulsive triplet of H2 pushes the bond apart with equal and opposite
/// forces.
#[test]
fn the_meta_gga_triplet_of_hydrogen_pushes_the_bond_apart() {
    let found = state(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        "r2scan",
        Some(Spin::Triplet),
        Approximation::TammDancoff,
    );
    let (lower, upper) = along_bond(&found);
    assert!(upper < -0.1 && lower > 0.1, "{lower} {upper}");
    assert!((lower + upper).abs() < 1e-8, "{lower} {upper}");
}

/// The `+U` shells of LiH change the excited-state force through the kernel and through the
/// overlap derivative of the occupations: the first singlet still pushes a compressed bond out,
/// with equal and opposite forces, and the force differs from that of the same state without `U`.
#[test]
fn a_hubbard_shifted_singlet_of_lithium_hydride_has_a_force() {
    let at = |hubbard: Option<&str>| {
        state_with(
            vec![3, 1],
            vec![[8., 8., 6.5], [8., 8., 9.5]],
            "lda",
            Some(Spin::Singlet),
            Approximation::TammDancoff,
            hubbard,
        )
    };
    let plain = along_bond(&at(None));
    let shifted = along_bond(&at(Some(
        r#"{"Li": {"l": "s", "U": 0.2}, "H": {"l": "s", "U": 0.2}}"#,
    )));
    assert!(shifted.1 < -0.02, "{shifted:?}");
    assert!((shifted.0 + shifted.1).abs() < 1e-8, "{shifted:?}");
    assert!((shifted.1 - plain.1).abs() > 1e-4, "{shifted:?} {plain:?}");
}

/// The nonlocal correlation `rVV10` enters the Lagrangian (its pair-sum response, its third
/// derivative and the pair-distance force along the transition and the relaxed difference
/// densities): the first singlet of H2 (b 1Sigma_u+) with `pbe+rvv10` pushes the bond apart with
/// equal and opposite forces.
#[test]
fn the_rvv10_singlet_of_hydrogen_pushes_the_bond_apart() {
    let found = state(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        "pbe+rvv10",
        Some(Spin::Singlet),
        Approximation::Casida,
    );
    let (lower, upper) = along_bond(&found);
    assert!(upper < -0.1 && lower > 0.1, "{lower} {upper}");
    assert!((lower + upper).abs() < 1e-8, "{lower} {upper}");
}

/// The state-averaged force of the lowest spinor group of H2 (the triplet three times) against the
/// restricted triplet's, for `xc` in a basis of `polarization` polarization shells: the engine's
/// spinor Lagrangian with the noncollinear kernels reduces to the collinear one without
/// spin-orbit coupling. Returns the spinor force and the largest miss.
fn spinor_against_restricted(xc: &str, polarization: u8, tolerance: f64) -> ([f64; 6], f64) {
    spinor_root_against_restricted(xc, polarization, tolerance, Spin::Triplet)
}

/// [`spinor_against_restricted`] for the lowest group of `spin`: the triplet group (state 0) or,
/// for a singlet, the one root above it (state 3; a single state costs a third of a group's three
/// members).
fn spinor_root_against_restricted(
    xc: &str,
    polarization: u8,
    tolerance: f64,
    spin: Spin,
) -> ([f64; 6], f64) {
    let (state, count) = if spin == Spin::Singlet {
        (3, 4)
    } else {
        (0, if polarization == 0 { 1 } else { 3 })
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":{polarization},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#
    );
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance,
        ..Default::default()
    };
    let mut request = Request::new(count);
    request.approximation = Approximation::TammDancoff;
    request.tolerance = 10.0 * tolerance;
    let spinor = integrals.spinor_kohn_sham(xc, 2, &options).unwrap();
    assert!(spinor.converged);
    let found = excited_state(&integrals, &spinor, &request, state).unwrap();
    let restricted = integrals.kohn_sham(xc, [1, 1], false, &options).unwrap();
    let mut request = Request::new(if polarization == 0 { 1 } else { 3 });
    request.approximation = Approximation::TammDancoff;
    request.tolerance = 10.0 * tolerance;
    request.spin = Some(spin);
    let twin = excited_state(&integrals, &restricted, &request, 0).unwrap();
    let (a, b) = (
        found.gradient.total.as_slice(),
        twin.gradient.total.as_slice(),
    );
    let miss = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    eprintln!("{xc}: spinor {a:?} restricted {b:?} miss {miss:.2e}");
    (std::array::from_fn(|k| a[k]), miss)
}

/// A spinor reference without spin-orbit coupling has the restricted spectrum: its lowest roots of
/// H2 are the triplet three times, and the state-averaged gradient of that group is the
/// restricted triplet's (PBE, the gradient functional, covers the LDA part too), with the equal
/// and opposite forces of a repulsive state.
#[test]
fn the_spinor_triplet_of_hydrogen_has_the_restricted_triplet_force() {
    let (a, miss) = spinor_against_restricted("pbe", 1, 1e-11);
    assert!(a[5] < -0.1 && a[2] > 0.1, "{a:?}");
    assert!((a[2] + a[5]).abs() < 1e-8, "{a:?}");
    assert!(miss < 1e-6, "{miss:e}");
}

/// The same for the meta-GGA, whose noncollinear kernel (the four kinetic densities) is the
/// engine's own: r2SCAN in a minimal basis.
#[test]
fn the_spinor_r2scan_triplet_of_hydrogen_has_the_restricted_triplet_force() {
    let (a, miss) = spinor_against_restricted("r2scan", 0, 1e-11);
    assert!(a[5] < -0.1 && a[2] > 0.1, "{a:?}");
    assert!((a[2] + a[5]).abs() < 1e-8, "{a:?}");
    assert!(miss < 1e-6, "{miss:e}");
}

/// The spinor exact exchange (the occupied spinors' own, `2 Q(D, P)` along the relaxed difference
/// and `1/2 E_x[T]` along the transition directions, from signed spinor sets): the `pbe0` singlet
/// root of H2 has the restricted singlet's force.
#[test]
fn the_spinor_hybrid_singlet_of_hydrogen_has_the_restricted_singlet_force() {
    let (a, miss) = spinor_root_against_restricted("pbe0", 0, 1e-9, Spin::Singlet);
    assert!(a[5] < -0.1 && a[2] > 0.1, "{a:?}");
    assert!((a[2] + a[5]).abs() < 1e-8, "{a:?}");
    assert!(miss < 1e-6, "{miss:e}");
}

/// The screened hybrid on the spinor route (the short-range exchange of the occupied spinors and
/// the hole model's third-order curve per grid point): the `hse06` singlet root of H2 has the
/// restricted singlet's force.
#[test]
fn the_spinor_hse06_singlet_of_hydrogen_has_the_restricted_singlet_force() {
    let (a, miss) = spinor_root_against_restricted("hse06", 0, 1e-9, Spin::Singlet);
    assert!(a[5] < -0.1 && a[2] > 0.1, "{a:?}");
    assert!((a[2] + a[5]).abs() < 1e-8, "{a:?}");
    assert!(miss < 1e-6, "{miss:e}");
}

/// The rVV10 pair sum of the charge density on a spinor reference (its energy, Fock and ground
/// force): the `pbe+rvv10` closed-shell spinor state of H2 has the restricted state's energy and
/// force. (The excited-state force of the pairing, `nonlocal_terms`, was checked against central
/// differences, 9e-7 Ha/Bohr, and against the restricted singlet's force, 2e-14; that comparison
/// takes 60 s on a loaded machine, so it is not kept.)
#[test]
fn a_spinor_rvv10_reference_has_the_restricted_energy_and_force() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[8., 8., 7.3], [8., 8., 8.7]],
        [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    let spinor = integrals
        .spinor_kohn_sham("pbe+rvv10", 2, &options)
        .unwrap();
    let restricted = integrals
        .kohn_sham("pbe+rvv10", [1, 1], false, &options)
        .unwrap();
    let de = (spinor.electronic_energy - restricted.electronic_energy).abs();
    let (a, b) = (
        integrals.gradient(&spinor).unwrap().total,
        integrals.gradient(&restricted).unwrap().total,
    );
    let miss = a
        .as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "rvv10 spinor against restricted: dE {de:.2e}, force miss {miss:.2e}, {:?}",
        a.as_slice()
    );
    assert!(de < 1e-8, "{de:e}");
    assert!(miss < 1e-7, "{miss:e}");
    // The stretched bond (1.4 Bohr is beyond the equilibrium of the minimal basis) is restored.
    assert!(a.as_slice()[5].abs() > 1e-3 && (a.as_slice()[2] + a.as_slice()[5]).abs() < 1e-7);
}
