//! Integration test verifying DFT+U crystal forces and stresses wiring.
use crate::periodic_gradient_crystals_support;
use crate::setup_shells_support;

use mandacaru_math::{Context, Error};
use mandacaru_models::{
    hubbard::Form, hubbard_request::Request, hubbard_slater::Ratios,
    hubbard_spinor::require_time_reversal_invariant, hubbard_spinor::Layout as SpinorLayout,
    hubbard_spinor::Occupation as SpinorOcc,
};
use mandacaru_paw::digest::dataset_content_sha256;
use mandacaru_periodic::{
    gradient::Derivatives, hubbard::Seed, hubbard::Shell, hubbard::Spec,
    response::forces as crystal_forces, response::stress_all_entries, scope,
    setup::parse::create_setup, setup::parse::AtomSpec, setup::parse::SetupInput,
    solver::Options as SolverOptions, stress_terms::crystal::crystal_strain,
    stress_terms::crystal::crystal_stress,
};
use nalgebra::{Matrix3, Vector3};
use periodic_gradient_crystals_support::{inputs, provider, Data};
use setup_shells_support::dataset;
use std::sync::Arc;

fn dummy_shell(u: f64) -> Shell {
    Shell {
        atom: 0,
        symbol: "Li".into(),
        l: 0,
        u,
        j: 0.,
        ratios: Ratios::default_for(0).unwrap(),
        projectors: vec![0],
        weights: vec![1.],
        basis: None,
        source: None,
        sphere_fraction: None,
        seed: Seed::Moment {
            n_electrons: 1.,
            moment: 0.,
        },
    }
}

#[test]
fn hubbard_crystal_forces_and_stress_refusals_and_acceptance() {
    let mut data = Data::load("lih");

    // 1. The projector-operator hook of a crystal with no +U is the sphere terms' (the crystal
    //    carries its setup block, so the exact sphere Hartree and exchange-correlation apply).
    assert!(data.crystal.hubbard_hook().is_some());
    scope::forces(&data.crystal).expect("plain crystal is differentiated");
    scope::stress(&data.crystal).expect("plain crystal stress is differentiated");

    // Inactive hubbard (U - J = 0)
    data.crystal.hubbard = Some(Spec {
        form: Form::Dudarev,
        projector: mandacaru_models::hubbard::Projector::Raw,
        shells: vec![dummy_shell(0.)],
    });
    assert!(!data.crystal.hubbard.as_ref().unwrap().is_active());
    assert!(data.crystal.hubbard_hook().is_some());
    scope::forces(&data.crystal).expect("inactive hubbard crystal is differentiated");
    scope::stress(&data.crystal).expect("inactive hubbard crystal stress is differentiated");

    // 2. Active hubbard (U = 0.1) on semilocal scalar crystal is ACCEPTED
    data.crystal.hubbard = Some(Spec {
        form: Form::Dudarev,
        projector: mandacaru_models::hubbard::Projector::Raw,
        shells: vec![dummy_shell(0.1)],
    });
    assert!(data.crystal.hubbard.as_ref().unwrap().is_active());
    assert!(data.crystal.hubbard_hook().is_some());
    scope::forces(&data.crystal).expect("active DFT+U semilocal crystal must be accepted");
    scope::stress(&data.crystal).expect("active DFT+U semilocal crystal stress must be accepted");

    // 3. Active Dudarev and Liechtenstein DFT+U on spinor crystal are both ACCEPTED
    data.crystal.spinor = true;
    scope::forces(&data.crystal).expect("Dudarev spinor DFT+U forces must be accepted");
    scope::stress(&data.crystal).expect("Dudarev spinor DFT+U stress must be accepted");
    data.crystal.hubbard.as_mut().unwrap().form = Form::Liechtenstein;
    scope::forces(&data.crystal).expect("Liechtenstein spinor DFT+U forces must be accepted");
    scope::stress(&data.crystal).expect("Liechtenstein spinor DFT+U stress must be accepted");
    data.crystal.hubbard.as_mut().unwrap().form = Form::Dudarev;
    data.crystal.spinor = false;

    // 4. A hybrid crystal with its PAW spheres and an active table is ACCEPTED when it is a scalar
    //    collinear one, the case the hybrid arm of the scope covers (its numbers are gated in
    //    `periodic_hubbard_hybrid_forces_and_stress.rs`, `periodic_hubbard_hybrid_reduced_mesh.rs`
    //    and `periodic_hubbard_hybrid_polarized.rs`) ...
    let mut hybrid = Data::load("lih_hse06");
    hybrid.crystal.hubbard = Some(Spec {
        form: Form::Dudarev,
        projector: mandacaru_models::hubbard::Projector::Raw,
        shells: vec![dummy_shell(0.1)],
    });
    assert!(hybrid.crystal.hubbard_hook().is_some());
    scope::forces(&hybrid.crystal).expect("a DFT+U hybrid crystal's forces must be accepted");
    scope::stress(&hybrid.crystal).expect("a DFT+U hybrid crystal's stress must be accepted");
    // Two spin channels and spinor crystals are accepted.
    hybrid.crystal.spins = 2;
    scope::forces(&hybrid.crystal).expect("two spin channels are in scope");
    scope::stress(&hybrid.crystal).expect("two spin channels are in scope");
    hybrid.crystal.spins = 1;
    hybrid.crystal.spinor = true;
    scope::forces(&hybrid.crystal)
        .expect("a spinor DFT+U hybrid crystal's forces must be accepted");
    scope::stress(&hybrid.crystal)
        .expect("a spinor DFT+U hybrid crystal's stress must be accepted");
    hybrid.crystal.spinor = false;
    // A semilocal crystal with the hybrid's name has no spheres to differentiate the exchange
    // with: that is the refusal it meets, not the DFT+U one.
    let original_functional = data.crystal.functional.clone();
    data.crystal.functional = "hse06".to_string();
    for error in [
        scope::forces(&data.crystal).expect_err("a hybrid without spheres must be refused"),
        scope::stress(&data.crystal).expect_err("a hybrid without spheres must be refused"),
    ] {
        assert!(
            matches!(&error, Error::Unsupported(m) if m.contains("PAW spheres")),
            "unexpected error: {error:?}"
        );
    }
    data.crystal.functional = original_functional;
}

#[test]
fn hubbard_provider_and_stress_wiring() {
    let mut data = Data::load("lih");
    data.crystal.hubbard = Some(Spec {
        form: Form::Dudarev,
        projector: mandacaru_models::hubbard::Projector::Raw,
        shells: vec![dummy_shell(0.2)],
    });

    let cores = data.cores();
    let prov = provider(&data, &cores);

    // Provider automatically carries the hubbard hook when crystal has active hubbard
    assert!(prov.hubbard().is_some());

    // Solve and obtain state
    let result = data.solve();
    let state = data.state(&result);

    // crystal_strain should successfully construct and carry the hubbard operator
    let strain_result = crystal_strain(
        &data.crystal.context,
        inputs(&data, &cores),
        (data.layout(), data.operators()),
        &data.crystal,
        (&data.options, &state),
        None,
    );
    assert!(
        strain_result.is_ok(),
        "crystal_strain failed: {:?}",
        strain_result.err()
    );

    let c_strain = strain_result.unwrap();
    // Verify frozen.hubbard is populated!
    assert!(
        c_strain.frozen.hubbard.is_some(),
        "frozen.hubbard must be populated in CrystalStrain"
    );
    let hub_ops = c_strain.frozen.hubbard.as_ref().unwrap();
    assert_eq!(hub_ops.len(), data.crystal.spins);
    assert_eq!(hub_ops[0].shape(), (data.crystal.p, data.crystal.p));

    // Calculate crystal stress
    let stress_res = crystal_stress(
        &data.crystal.context,
        inputs(&data, &cores),
        (data.layout(), data.operators()),
        &data.crystal,
        (&data.options, &state),
        None,
    );
    assert!(
        stress_res.is_ok(),
        "crystal_stress failed: {:?}",
        stress_res.err()
    );
    let stress = stress_res.unwrap();
    assert!(stress.volume > 0.0);
    assert!(stress.pressure().is_finite());
}

fn dim_setup_input(
    ctx: &Context,
    library: &str,
    species: [&str; 2],
    lattice: Matrix3<f64>,
    fractional: [[f64; 3]; 2],
    moments: [f64; 2],
    spinor: bool,
    spin: bool,
    mesh: Option<([usize; 3], bool)>,
    symmetry: bool,
    hubbard_json: Option<&str>,
) -> (SetupInput, Vec<Arc<mandacaru_paw::record::PawDataset>>) {
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join(library);
    let files: Vec<_> = species
        .iter()
        .map(|s| {
            let path = root.join(format!("{s}.parquet"));
            (
                path.to_string_lossy().into_owned(),
                dataset_content_sha256(ctx, &path).unwrap(),
            )
        })
        .collect();
    let datasets: Vec<_> = species
        .iter()
        .map(|s| Arc::new(dataset(ctx, library, s)))
        .collect();
    let (kpoints_frac, weights) = if mesh.is_some() {
        (vec![], vec![])
    } else {
        (vec![[-0.25, 0., 0.], [0.25, 0., 0.]], vec![0.5, 0.5])
    };
    let input = SetupInput {
        mesh,
        recipes: None,
        projector_basis: "raw".into(),
        lattice,
        grid_shape: [20, 20, 20],
        atoms: [0, 1]
            .into_iter()
            .map(|i| AtomSpec {
                species: i,
                symbol: species[i].into(),
                fractional: fractional[i],
                moment: moments[i],
            })
            .collect(),
        kpoints_frac,
        weights,
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor,
        spin,
        symmetry,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(files),
        hubbard_u: hubbard_json.map(|s| Request::parse(s).unwrap()),
        charge: None,
    };
    (input, datasets)
}

fn skew_cuh_lattice() -> Matrix3<f64> {
    // Columns are primitive lattice vectors in Bohr (~4.2 A anisotropic skew cell).
    Matrix3::new(7.8, 0.3, 0.1, 0.2, 8.1, 0.25, 0.15, 0.2, 8.4)
}

fn check_stress_and_forces_fd(
    ctx: &Context,
    library: &str,
    spinor: bool,
    spin: bool,
    moments: [f64; 2],
    entries: &[(usize, usize)],
    check_forces: bool,
    hub_spec: &str,
    oracle: bool,
) {
    // With `oracle` false the stress and the forces are sanity checks (finite, symmetric, not
    // zero, the translational sum rule) without the reconverged displaced and strained solves; the
    // family's finite-difference checks are `an_anisotropic_dft_plus_u_crystal_has_stress_and_forces_matching_finite_differences`
    // and `orthonormal_projector_crystal_forces_and_stress_match_fd`.
    let lattice = skew_cuh_lattice();
    let fractional = [[0.15, 0.18, 0.20], [0.51, 0.22, 0.23]];
    let (input, datasets) = dim_setup_input(
        ctx,
        library,
        ["Cu", "H"],
        lattice,
        fractional,
        moments,
        spinor,
        spin,
        None,
        false,
        Some(hub_spec),
    );
    let setup = create_setup(ctx, input, datasets).unwrap();
    let crystal = setup.build(ctx).unwrap();
    let opts = SolverOptions {
        tolerance: 1e-11,
        density_tolerance: 1e-9,
        max_iterations: 150,
        ..SolverOptions::default()
    };
    let result = crystal.solve(&opts).unwrap();
    assert!(result.converged, "reference DFT+U SCF did not converge");
    assert!(result.hubbard_energy.is_some());

    if !entries.is_empty() {
        // 1. Finite-difference stress oracle (reconverged free energy at fixed discretization
        //    pins)
        let stress = stress_all_entries(&crystal, &result).unwrap();
        let h_strain = 5e-4;
        for &(a, b) in entries {
            if !oracle {
                let (here, there) = (stress.gradient[a][b], stress.gradient[b][a]);
                println!(
                    "spinor={spinor} stress entry ({a},{b}) {here:.6e}, transposed {there:.6e}"
                );
                assert!(
                    here.is_finite() && here.abs() > 1e-6 && (here - there).abs() < 1e-5,
                    "spinor={spinor} stress entry ({a},{b}): {here:e}, transposed {there:e}"
                );
                continue;
            }
            let eval_strain = |eps_val: f64| -> f64 {
                let mut eps = Matrix3::zeros();
                eps[(a, b)] = eps_val;
                let strained = setup
                    .with_geometry(ctx, &((Matrix3::identity() + eps) * lattice), &fractional)
                    .unwrap();
                let state = strained
                    .build(ctx)
                    .unwrap()
                    .solve_with(&opts, Some(&result), None)
                    .unwrap();
                assert!(state.converged, "strained DFT+U SCF did not converge");
                state.free_energy
            };
            let fd = (eval_strain(h_strain) - eval_strain(-h_strain)) / (2. * h_strain);
            let err = (stress.gradient[a][b] - fd).abs();
            assert!(
                err < 2e-5,
                "spinor={spinor} stress dF/d eps_{a}{b}: analytic {:.8e}, fd {:.8e}, diff {err:.2e}",
                stress.gradient[a][b],
                fd
            );
        }
    }

    if check_forces {
        // 2. Finite-difference force oracle (-dF/dtau_X) and translational sum rule
        let forces = crystal_forces(&crystal, &result).unwrap();
        let total_force: [f64; 3] =
            std::array::from_fn(|ax| forces.iter().map(|f| f[ax]).sum::<f64>());
        assert!(
            total_force.iter().all(|f| f.abs() < 5e-4),
            "DFT+U translational sum rule broken: {total_force:?}"
        );
        if !oracle {
            println!("spinor={spinor} force on the first atom {:?}", forces[0]);
            assert!(
                forces.iter().flatten().all(|f| f.is_finite())
                    && forces[0].iter().any(|f| f.abs() > 1e-4),
                "spinor={spinor} forces {forces:?}"
            );
            return;
        }
        let inv_lat = lattice.try_inverse().unwrap();
        let h_pos = 1e-3;
        for axis in 0..3 {
            let eval_disp = |disp: f64| -> f64 {
                let mut moved = fractional;
                let mut cart = Vector3::zeros();
                cart[axis] = disp;
                let dfrac = inv_lat * cart;
                for j in 0..3 {
                    moved[0][j] += dfrac[j];
                }
                let displaced = setup.with_geometry(ctx, &lattice, &moved).unwrap();
                let state = displaced
                    .build(ctx)
                    .unwrap()
                    .solve_with(&opts, Some(&result), None)
                    .unwrap();
                assert!(state.converged, "displaced DFT+U SCF did not converge");
                state.free_energy
            };
            let fd_force = -(eval_disp(h_pos) - eval_disp(-h_pos)) / (2. * h_pos);
            let err = (forces[0][axis] - fd_force).abs();
            assert!(
                err < 5e-5,
                "spinor={spinor} force[0][{axis}]: analytic {:.8e}, fd {:.8e}, diff {err:.2e}",
                forces[0][axis],
                fd_force
            );
        }
    }
}

/// The analytic DFT+U crystal stress and forces match reconverged finite differences on an
/// anisotropic skew PAW-LCAO cell (diagonal and shear strains).
#[test]
fn an_anisotropic_dft_plus_u_crystal_has_stress_and_forces_matching_finite_differences() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    check_stress_and_forces_fd(
        &ctx,
        "lda-sr",
        false,
        false,
        [0., 0.],
        &[(0, 1)],
        true,
        r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5}}"#,
        true,
    );
}

/// Spinor DFT+U on a symmetric cell: the SCF on the mesh reduced by the (magnetic, double-group)
/// symmetry is the SCF on the full mesh, for the nonmagnetic time-reversal-invariant CuH or the
/// magnetic NiH (open 3d shell, U = 4 eV, J = 0.5 eV): free energy, Hubbard energy and shell
/// occupation, and the occupation keeps its time-reversal invariance or its spin polarization.
fn check_spinor_reduced_mesh_parity(
    spin: bool,
    species: [&str; 2],
    moments: [f64; 2],
    hub_spec: &str,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let opts = SolverOptions {
        tolerance: 1e-10,
        density_tolerance: 1e-8,
        max_iterations: 150,
        ..SolverOptions::default()
    };
    let sym_lat = Matrix3::from_diagonal(&Vector3::new(8.0, 8.0, 8.0));
    let sym_frac = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.35]];
    let mut results = Vec::new();
    for symmetry in [true, false] {
        let (input, datasets) = dim_setup_input(
            &ctx,
            "lda-fr",
            species,
            sym_lat,
            sym_frac,
            moments,
            true,
            spin,
            Some(([2, 2, 1], true)),
            symmetry,
            Some(hub_spec),
        );
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let crystal = setup.build(&ctx).unwrap();
        let res = crystal.solve(&opts).unwrap();
        assert!(
            res.converged,
            "spinor +U (spin={spin}, symmetry={symmetry}) did not converge"
        );
        results.push((crystal, res));
    }
    let ((c_sym, r_sym), (c_full, r_full)) = (&results[0], &results[1]);
    assert!(c_sym.points.len() < c_full.points.len());
    assert!(
        (r_sym.free_energy - r_full.free_energy).abs() < 1e-7,
        "spin={spin}: free_energy mismatch sym={} full={}",
        r_sym.free_energy,
        r_full.free_energy
    );
    let eu_sym = r_sym.hubbard_energy.unwrap();
    let eu_full = r_full.hubbard_energy.unwrap();
    assert!(
        (eu_sym - eu_full).abs() < 1e-7,
        "spin={spin}: hubbard_energy mismatch sym={eu_sym} full={eu_full}"
    );
    let occ_sym = &r_sym.hubbard.as_ref().unwrap().occupations[0];
    let occ_full = &r_full.hubbard.as_ref().unwrap().occupations[0];
    let occ_diff = occ_sym
        .iter()
        .zip(occ_full)
        .map(|(a, b)| (a - b).norm())
        .fold(0., f64::max);
    assert!(
        occ_diff < 5e-6,
        "spin={spin}: 10x10 occupation diff reduced vs full = {occ_diff:e}"
    );
    let spinor_occ = SpinorOcc::new(&ctx, SpinorLayout::new(2, false).unwrap(), occ_sym).unwrap();
    if !spin {
        require_time_reversal_invariant(&spinor_occ, 1e-10).unwrap();
    } else {
        let svec = spinor_occ.spin_vector();
        assert!(
            svec.iter().map(|x| x * x).sum::<f64>().sqrt() > 1e-2,
            "magnetic spinor +U shell lost spin polarization: {svec:?}"
        );
    }
}

#[test]
fn spinor_dudarev_nonmagnetic_reduced_mesh_matches_full_mesh() {
    check_spinor_reduced_mesh_parity(
        false,
        ["Cu", "H"],
        [0., 0.],
        r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5}}"#,
    );
}

#[test]
fn spinor_dudarev_magnetic_reduced_mesh_matches_full_mesh() {
    check_spinor_reduced_mesh_parity(
        true,
        ["Ni", "H"],
        [2.0, 0.],
        r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.5}}"#,
    );
}

#[test]
fn spinor_liechtenstein_nonmagnetic_reduced_mesh_matches_full_mesh() {
    check_spinor_reduced_mesh_parity(
        false,
        ["Cu", "H"],
        [0., 0.],
        r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#,
    );
}

#[test]
fn spinor_liechtenstein_magnetic_reduced_mesh_matches_full_mesh() {
    check_spinor_reduced_mesh_parity(
        true,
        ["Ni", "H"],
        [2.0, 0.],
        r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#,
    );
}

const SPINOR_DUDAREV_CUH: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5}}"#;
const SPINOR_LIECHTENSTEIN_CUH: &str =
    r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#;

/// A sanity check of the analytic spinor DFT+U stress of skew CuH (axial and shear entry: finite,
/// not zero, symmetric), Dudarev form. The family's finite-difference checks are the anisotropic
/// collinear and the orthonormal-projector tests.
#[test]
fn spinor_dudarev_stress_is_finite_nonzero_and_symmetric() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    check_stress_and_forces_fd(
        &ctx,
        "lda-fr",
        true,
        false,
        [0., 0.],
        &[(0, 0), (0, 1)],
        false,
        SPINOR_DUDAREV_CUH,
        false,
    );
}

/// A sanity check of the analytic spinor DFT+U force of skew CuH (finite, not zero, summing to
/// zero), Dudarev form.
#[test]
fn spinor_dudarev_forces_are_finite_nonzero_and_sum_to_zero() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    check_stress_and_forces_fd(
        &ctx,
        "lda-fr",
        true,
        false,
        [0., 0.],
        &[],
        true,
        SPINOR_DUDAREV_CUH,
        false,
    );
}

/// [`spinor_dudarev_stress_is_finite_nonzero_and_symmetric`] in the Liechtenstein form.
#[test]
fn spinor_liechtenstein_stress_is_finite_nonzero_and_symmetric() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    check_stress_and_forces_fd(
        &ctx,
        "lda-fr",
        true,
        false,
        [0., 0.],
        &[(0, 0), (0, 1)],
        false,
        SPINOR_LIECHTENSTEIN_CUH,
        false,
    );
}

/// [`spinor_dudarev_forces_are_finite_nonzero_and_sum_to_zero`] in the Liechtenstein form.
#[test]
fn spinor_liechtenstein_forces_are_finite_nonzero_and_sum_to_zero() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    check_stress_and_forces_fd(
        &ctx,
        "lda-fr",
        true,
        false,
        [0., 0.],
        &[],
        true,
        SPINOR_LIECHTENSTEIN_CUH,
        false,
    );
}

/// What a Liechtenstein CuH test checks after its one SCF: the analytic stress (finite, non-trivial,
/// symmetric), the analytic forces (finite, non-trivial, summing to zero) and, for one functional
/// only, the forces against a reconverged central difference (two displaced SCFs). The form has no
/// other derivative oracle, so that one stays; the other functionals are sanity checks of the
/// wiring (the owner's directive of 2026-11-25).
#[derive(Clone, Copy, PartialEq)]
enum Check {
    Stress,
    Force,
    ForceFd,
}

const STRESS_AND_FORCE: [Check; 2] = [Check::Stress, Check::Force];
const STRESS_FORCE_AND_FD: [Check; 3] = [Check::Stress, Check::Force, Check::ForceFd];

/// The functionals whose Liechtenstein CuH test is a one-point, coarse-grid, loose-tolerance wiring check
/// (the two most expensive ones).
const SANITY_FUNCTIONALS: [&str; 2] = ["r2scan+rvv10", "hse06"];

fn check_liechtenstein_functionals(
    functionals: &[&str],
    checks: &[Check],
    spinor: bool,
    spin: bool,
    library: &str,
    species: [&str; 2],
    moments: [f64; 2],
    hub_spec: &str,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let lattice = skew_cuh_lattice();
    let fractional = [[0.15, 0.18, 0.20], [0.51, 0.22, 0.23]];

    for &functional in functionals {
        let opts = if SANITY_FUNCTIONALS.contains(&functional) {
            SolverOptions {
                tolerance: 1e-8,
                density_tolerance: 1e-6,
                width: 0.01,
                max_iterations: 300,
                ..SolverOptions::default()
            }
        } else {
            SolverOptions {
                tolerance: 1e-10,
                density_tolerance: 1e-8,
                width: 0.01,
                max_iterations: 300,
                ..SolverOptions::default()
            }
        };
        let (mut input, datasets) = dim_setup_input(
            &ctx,
            library,
            species,
            lattice,
            fractional,
            moments,
            spinor,
            spin,
            None,
            false,
            Some(hub_spec),
        );
        input.functional = functional.into();
        if SANITY_FUNCTIONALS.contains(&functional) {
            // The meta-GGA with nonlocal correlation costs the sum of `r2scan` and `pbe+rvv10`
            // (35 s and 37 s on the two k-points, 2026-12-17), the spinor hybrid more than its 90 s. The cell is non-magnetic, so the
            // time-reversed partner of the one point has the same density, energy and stress, and
            // the one point of weight one is the same model at half the cost.
            input.kpoints_frac = vec![[0.25, 0., 0.]];
            input.weights = vec![1.];
            // A wiring check of the derivatives (finite, symmetric, summing to zero), not a
            // converged number: the grid and the SCF tolerances are those of a sanity run.
            input.grid_shape = [18, 18, 18];
        }
        // The analytic derivative and the difference are those of one model, whatever its basis; a
        // basis confined by 1 eV is shorter than the default of 0.1 eV, and every setup of the
        // reconverged states (the cost of a small cell) grows with the images that reach a sphere.
        input.recipes = Some(
            species
                .iter()
                .map(|symbol| {
                    (
                        symbol.to_string(),
                        serde_json::json!({
                            "zetas": 1,
                            "polarizations": 0,
                            "cutoff": "auto",
                            "energy_shift": 1.0,
                        }),
                    )
                })
                .collect(),
        );
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let crystal = setup.build(&ctx).unwrap();
        let result = crystal.solve(&opts).unwrap();
        assert!(
            result.converged,
            "Liechtenstein CuH {functional} (spinor={spinor}, spin={spin}) SCF did not converge"
        );
        assert!(result.hubbard_energy.is_some());

        if checks.contains(&Check::Stress) {
            // The analytic stress is finite, non-trivial and symmetric (the energy does not
            // change under a rotation of the cell: dE/d eps_ab = dE/d eps_ba).
            let stress = stress_all_entries(&crystal, &result).unwrap();
            let mut scale = 0f64;
            let mut asymmetry = 0f64;
            for a in 0..3 {
                for b in 0..3 {
                    let entry = stress.gradient[a][b];
                    assert!(
                        entry.is_finite(),
                        "{functional}: stress entry {a}{b} {entry}"
                    );
                    scale = scale.max(entry.abs());
                    asymmetry = asymmetry.max((entry - stress.gradient[b][a]).abs());
                }
            }
            assert!(scale > 1e-2, "{functional}: a trivial stress {scale:e}");
            // Measured 2026-12-08 on all eight tests: the asymmetry is 1.45e-8 to 1.52e-8 of
            // entries up to 0.13 (the free-energy derivative in Ha) with the linearized sphere
            // terms. The exact sphere xc of the two PBE tests (angular rule of degree 17, whose
            // potential is good to 2e-7, `SPHERE_DEGREE`) leaves 5.7e-7 to 5.9e-7: the rule's own
            // rotational error. The gate is 3.4 times the largest.
            assert!(
                asymmetry < 2e-6,
                "Liechtenstein CuH {functional} (spinor={spinor}, spin={spin}) stress asymmetry {asymmetry:.3e} of {scale:.3e}"
            );
        }

        if checks.contains(&Check::Force) {
            // The forces are finite, non-trivial and sum to zero (translational invariance).
            let forces = crystal_forces(&crystal, &result).unwrap();
            let total_force: [f64; 3] =
                std::array::from_fn(|ax| forces.iter().map(|f| f[ax]).sum::<f64>());
            assert!(
                total_force.iter().all(|f| f.abs() < 1e-2),
                "Liechtenstein CuH {functional} (spinor={spinor}, spin={spin}) translational sum rule: {total_force:?}"
            );
            assert!(
                forces.iter().flatten().all(|f| f.is_finite()),
                "{functional}: forces {forces:?}"
            );
            let largest = forces.iter().flatten().fold(0f64, |m, f| m.max(f.abs()));
            assert!(largest > 1e-5, "{functional}: trivial forces {largest:e}");
            if checks.contains(&Check::ForceFd) {
                // The one derivative oracle of the Liechtenstein form: the force along axis 0
                // against a reconverged central difference of the free energy.
                let h_pos = 1e-3;
                let eval_disp = |disp: f64| -> f64 {
                    let mut moved = fractional;
                    let dfrac = lattice.try_inverse().unwrap() * Vector3::new(disp, 0., 0.);
                    for j in 0..3 {
                        moved[0][j] += dfrac[j];
                    }
                    let displaced = setup.with_geometry(&ctx, &lattice, &moved).unwrap();
                    let state = displaced
                        .build(&ctx)
                        .unwrap()
                        .solve_with(&opts, Some(&result), None)
                        .unwrap();
                    assert!(state.converged, "displaced {functional} SCF failed");
                    state.free_energy
                };
                let fd_force = -(eval_disp(h_pos) - eval_disp(-h_pos)) / (2. * h_pos);
                let err = (forces[0][0] - fd_force).abs();
                assert!(
                    err < 5e-5,
                    "Liechtenstein CuH {functional} (spinor={spinor}) force[0][0]: analytic {:.8e}, fd {:.8e}, diff {err:.2e}",
                    forces[0][0],
                    fd_force
                );
            }
        }
    }
}

/// One functional of the non-magnetic CuH cell, scalar (`pbe-sr`) or spinor (`pbe-fr`), and the
/// checks to run for it.
fn check_liechtenstein_cuh(spinor: bool, functional: &str, checks: &[Check]) {
    check_liechtenstein_functionals(
        &[functional],
        checks,
        spinor,
        false,
        if spinor { "pbe-fr" } else { "pbe-sr" },
        ["Cu", "H"],
        [0., 0.],
        r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.6, "form": "liechtenstein", "f4_f2": 0.7}}"#,
    );
}

#[test]
fn liechtenstein_cuh_unpolarized_pbe_forces_and_stress() {
    check_liechtenstein_cuh(false, "pbe", &STRESS_FORCE_AND_FD);
}

#[test]
fn liechtenstein_cuh_unpolarized_pbe_rvv10_forces_and_stress() {
    check_liechtenstein_cuh(false, "pbe+rvv10", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_unpolarized_r2scan_forces_and_stress() {
    check_liechtenstein_cuh(false, "r2scan", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_unpolarized_r2scan_rvv10_forces_and_stress() {
    check_liechtenstein_cuh(false, "r2scan+rvv10", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_spinor_pbe_forces_and_stress() {
    check_liechtenstein_cuh(true, "pbe", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_spinor_pbe_rvv10_forces_and_stress() {
    check_liechtenstein_cuh(true, "pbe+rvv10", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_spinor_r2scan_forces_and_stress() {
    check_liechtenstein_cuh(true, "r2scan", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_spinor_r2scan_rvv10_forces_and_stress() {
    check_liechtenstein_cuh(true, "r2scan+rvv10", &STRESS_AND_FORCE);
}

#[test]
fn liechtenstein_cuh_spinor_hse06_forces_and_stress() {
    check_liechtenstein_cuh(true, "hse06", &STRESS_AND_FORCE);
}

#[test]
fn orthonormal_projector_crystal_forces_and_stress_match_fd() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let opts = SolverOptions {
        tolerance: 1e-11,
        density_tolerance: 1e-10,
        width: 0.01,
        max_iterations: 300,
        ..SolverOptions::default()
    };
    let lattice = skew_cuh_lattice();
    let fractional = [[0.15, 0.18, 0.20], [0.51, 0.22, 0.23]];
    let inv_lat = lattice.try_inverse().unwrap();
    let hub_spec =
        r#"{"Cu": {"l": "d", "U": 6.0, "J": 0.0, "form": "dudarev", "projector": "orthonormal"}}"#;
    let (mut input, datasets) = dim_setup_input(
        &ctx,
        "lda-sr",
        ["Cu", "H"],
        lattice,
        fractional,
        [0., 0.],
        false,
        false,
        None,
        false,
        Some(hub_spec),
    );
    input.functional = "lda".into();
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let crystal = setup.build(&ctx).unwrap();
    let result = crystal.solve(&opts).unwrap();
    assert!(result.converged);

    // 1. Analytic crystal forces vs reconverged central FD (< 1e-6 Ha/Bohr).
    let forces = crystal_forces(&crystal, &result).unwrap();
    let h_pos = 1e-3;
    let eval_disp = |disp: f64| -> f64 {
        let mut moved = fractional;
        let dfrac = inv_lat * Vector3::new(disp, 0., 0.);
        for j in 0..3 {
            moved[0][j] += dfrac[j];
        }
        let displaced = setup.with_geometry(&ctx, &lattice, &moved).unwrap();
        let state = displaced
            .build(&ctx)
            .unwrap()
            .solve_with(&opts, Some(&result), None)
            .unwrap();
        assert!(state.converged);
        state.free_energy
    };
    let fd_force = -(eval_disp(h_pos) - eval_disp(-h_pos)) / (2. * h_pos);
    let force_err = (forces[0][0] - fd_force).abs();
    assert!(
        force_err < 1e-6,
        "orthonormal crystal force[0][0]: analytic {:.8e}, fd {:.8e}, diff {force_err:.2e}",
        forces[0][0],
        fd_force
    );

    // 2. Analytic crystal stress vs reconverged central FD (< 1e-6 Ha).
    let stress = stress_all_entries(&crystal, &result).unwrap();
    let h_strain = 5e-4;
    for (a, b) in [(0, 0), (0, 1)] {
        let eval_strain = |eps_val: f64| -> f64 {
            let mut eps = Matrix3::zeros();
            eps[(a, b)] = eps_val;
            let strained = setup
                .with_geometry(&ctx, &((Matrix3::identity() + eps) * lattice), &fractional)
                .unwrap();
            let state = strained
                .build(&ctx)
                .unwrap()
                .solve_with(&opts, Some(&result), None)
                .unwrap();
            assert!(state.converged);
            state.free_energy
        };
        let fd = (eval_strain(h_strain) - eval_strain(-h_strain)) / (2. * h_strain);
        let err = (stress.gradient[a][b] - fd).abs();
        assert!(
            err < 1e-6,
            "orthonormal crystal stress dF/d eps_{a}{b}: analytic {:.8e}, fd {:.8e}, diff {err:.2e}",
            stress.gradient[a][b],
            fd
        );
    }
}
