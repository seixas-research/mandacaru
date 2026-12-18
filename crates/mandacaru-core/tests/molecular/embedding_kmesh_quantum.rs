//! A k-mesh embedding handed to the quantum solvers: the maximally localized Wannier functions of
//! the occupied bands of a 3 x 1 x 1 mesh of an H4 chain cell (two different H2 molecules per
//! cell) choose the active site, the function of the home cell that belongs to A is placed in
//! the Born-von Karman supercell (`MolecularIntegrals::bloch_functions`: the mesh is that
//! supercell), and the supercell embedding with that A is the Hamiltonian of the quantum
//! solvers (VQE, ADAPT-VQE, VASQA, VALSQA), whose exchange image terms are the supercell's. The
//! embedded Kohn-Sham problem recovers the whole crystal. Needs `MANDACARU_PAW_PATH`.
use crate::embedding_quantum::{solve_everything, tight};
use crate::paw_supercell_support::{cells_of, Primitive};
use mandacaru_math::Context;
use mandacaru_molecular::embedding::bloch::{KPartition, KReference};
use mandacaru_molecular::embedding::{ActiveOptions, Reference, Region};
use mandacaru_molecular::MolecularIntegrals;
use mandacaru_periodic::fock_at::mesh_setup;
use mandacaru_periodic::wannier::{setup::Wannier, Options as WannierOptions};
use nalgebra::Matrix3;
use serde_json::json;
use std::sync::Arc;

/// Two different H2 molecules (bonds 1.4 and 1.6 Bohr) in a 12 Bohr cell along a_1.
fn chain() -> Primitive {
    Primitive {
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(12., 8., 8.)),
        shape: [30, 20, 20],
        atoms: vec![
            ("H", [2.3 / 12., 0.5, 0.5]),
            ("H", [3.7 / 12., 0.5, 0.5]),
            ("H", [7.9 / 12., 0.5, 0.5]),
            ("H", [9.5 / 12., 0.5, 0.5]),
        ],
    }
}

#[test]
fn embedding_kmesh_mlwf_site_is_solved_by_every_quantum_method() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let mesh = [3usize, 1, 1];
        let primitive = Arc::new(cells_of(&ctx, "lda-sr", false, &chain(), 1, [0.; 3]));
        // The crystal of the mesh and its Wannier functions.
        let setup = Arc::new(mesh_setup(&ctx, &primitive, mesh, "lda", None).unwrap());
        let crystal = Arc::new(setup.build(&ctx).unwrap());
        let state = Arc::new(
            crystal
                .solve(&mandacaru_periodic::solver::Options {
                    tolerance: 1e-10,
                    density_tolerance: 1e-8,
                    width: 1e-3,
                    ..Default::default()
                })
                .unwrap(),
        );
        assert!(state.converged);
        let reference_k = KReference::new(&crystal, &state).unwrap();
        let request = json!({
            "size": [3, 1, 1],
            "bands": [0, 1],
            "trials": [
                {"center": [3.0, 4., 4.], "orbital": "s"},
                {"center": [8.7, 4., 4.], "orbital": "s"},
            ],
        });
        let wannier = Wannier::build(
            crystal.clone(),
            state.clone(),
            setup.clone(),
            &request.to_string(),
            &WannierOptions::default(),
        )
        .unwrap();
        let partition = KPartition::mlwf(&crystal, &reference_k, &wannier, &[0, 1]).unwrap();
        assert_eq!(partition.report.n_a, vec![1]);
        let channel = &wannier.channels[0];
        let mut points = Vec::new();
        let mut gauge = Vec::new();
        for k in 0..crystal.points.len() {
            let all = &channel.frames[k].coefficients * &channel.localized.gauge[k];
            let kept: Vec<usize> = partition.report.functions[0]
                .iter()
                .enumerate()
                .filter(|(_, f)| f.active)
                .map(|(n, _)| n)
                .collect();
            points.push(crystal.points[k].fractional);
            gauge.push(nalgebra::DMatrix::from_fn(
                all.nrows(),
                kept.len(),
                |i, j| all[(i, kept[j])],
            ));
        }
        // The supercell of the mesh: A is the home cell's function of A.
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, primitive.clone(), mesh, Some(1e-11)).unwrap();
        let state_sc = integrals.kohn_sham("lda", [6, 6], false, &tight()).unwrap();
        assert!(state_sc.converged);
        let whole = state_sc.electronic_energy + integrals.nuclear;
        let reference = Reference::from_mean_field(&state_sc).unwrap();
        let active = integrals
            .bloch_functions(&points, &gauge, [0, 0, 0])
            .unwrap();
        // The function is a unit vector of the supercell's occupied space.
        let norm = (active.transpose() * &active)[(0, 0)];
        assert!((norm - 1.).abs() < 1e-6, "{norm}");
        let embedding = integrals
            .embed_active(&reference, Region::Atoms(vec![0, 1]), &[active], "mlwf")
            .unwrap();
        let report = &embedding.partition.report;
        assert_eq!((report.n_a, report.n_b), ([1, 1], [5, 5]));
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        assert!(embedded.converged);
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        eprintln!(
            "k-mesh MLWF site in the Born-von Karman supercell: recovery error {error:.3e} Ha, \
             max|gA S gB| {:.2e}",
            report.overlap_residual[0]
        );
        assert!(error.abs() < 1e-8, "{error:e}");
        let built = embedding
            .hamiltonian(
                &integrals,
                &embedded,
                &ActiveOptions {
                    frozen: 0,
                    active_orbitals: Some(2),
                    buffer: None,
                },
            )
            .unwrap();
        assert_eq!(built.model.particles, [1, 1]);
        solve_everything(&ctx, "k-mesh MLWF site", &built, "fermionic", whole);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// SPADE on the same mesh through its supercell (the Born-von Karman cell of the 3 x 1 x 1
/// mesh): the cut at the singular-value gap picks the active site, and every quantum solver
/// reaches the exact energy of the active space.
#[test]
fn embedding_kmesh_spade_site_is_solved_by_every_quantum_method() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let mesh = [3usize, 1, 1];
        let primitive = Arc::new(cells_of(&ctx, "lda-sr", false, &chain(), 1, [0.; 3]));
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, primitive, mesh, Some(1e-11)).unwrap();
        let state = integrals.kohn_sham("lda", [6, 6], false, &tight()).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let mut options = mandacaru_molecular::embedding::EmbeddingOptions::atoms(vec![0, 1]);
        options.localizer = "spade".into();
        let embedding = integrals.embed(&state, &options).unwrap();
        let record = &embedding.partition.report.selections[0];
        eprintln!(
            "k-mesh SPADE: A holds {} of {} orbitals, gap {:.4}, sigma {:.4?}",
            record.active,
            record.singular_values.len(),
            record.gap,
            record.singular_values
        );
        assert_eq!(embedding.partition.report.n_a, [1, 1]);
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        assert!(embedded.converged);
        let error = embedding.dft_in_dft_energy(&integrals, &embedded) - whole;
        assert!(error.abs() < 1e-8, "{error:e}");
        let built = embedding
            .hamiltonian(
                &integrals,
                &embedded,
                &ActiveOptions {
                    frozen: 0,
                    active_orbitals: Some(2),
                    buffer: None,
                },
            )
            .unwrap();
        solve_everything(&ctx, "k-mesh SPADE site", &built, "fermionic", whole);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The public route (`EmbeddingSpec`, as `Mandacaru(embedding={"localization": "mlwf", ...})`
/// reaches it): the Wannier functions are made inside the pipeline from the centers of the
/// request, the embedded problem recovers the whole mesh, and the diagnostics hold the centers,
/// spreads and the active functions. A molecular route is refused by name.
#[test]
fn embedding_kmesh_mlwf_route_reports_the_wannier_functions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let mesh = [3usize, 1, 1];
        let primitive = Arc::new(cells_of(&ctx, "lda-sr", false, &chain(), 1, [0.; 3]));
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, primitive, mesh, Some(1e-11)).unwrap();
        let state = integrals.kohn_sham("lda", [6, 6], false, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let angstrom = mandacaru_math::units::BOHR_TO_ANGSTROM;
        let spec = json!({
            "active_atoms": [0, 1], "localization": "mlwf", "frozen": 0, "active_orbitals": 2,
            "wannier": {"centers": [
                [3.0 * angstrom, 4. * angstrom, 4. * angstrom],
                [8.7 * angstrom, 4. * angstrom, 4. * angstrom],
            ]},
        });
        let spec = mandacaru_molecular::embedding::EmbeddingSpec::parse(&spec.to_string()).unwrap();
        assert!(spec.citations().contains(&"Marzari1997"));
        let problem = integrals.embedded_problem(&state, &spec, &tight()).unwrap();
        let error = problem.dft_in_dft_energy - whole;
        let record = &problem.diagnostics["mlwf"];
        eprintln!("mlwf route: recovery {error:.3e} Ha, record {record}");
        assert!(error.abs() < 1e-8, "{error:e}");
        let functions = record["spin_channels"][0]["functions"].as_array().unwrap();
        assert_eq!(functions.len(), 2);
        assert_eq!(functions.iter().filter(|f| f["active"] == true).count(), 1);
        assert!(functions
            .iter()
            .all(|f| f["spread_bohr2"].as_f64().unwrap() > 0.));
        assert_eq!(record["spin_channels"][0]["electrons_active_per_cell"], 2);
        // An active atom outside the home cell is refused by name.
        let outside = json!({
            "active_atoms": [4], "localization": "mlwf",
            "wannier": {"centers": [[1., 1., 1.], [2., 1., 1.]]},
        });
        let outside =
            mandacaru_molecular::embedding::EmbeddingSpec::parse(&outside.to_string()).unwrap();
        let message = integrals
            .embedded_problem(&state, &outside, &tight())
            .err()
            .expect("an atom outside the home cell is refused")
            .to_string();
        assert!(message.contains("home cell"), "{message}");
        // The generic (molecular) route has no Bloch states to localize.
        let molecular = mandacaru_molecular::embedding::localize::localizer::<f64>(
            "mlwf",
            mandacaru_molecular::embedding::Population::Lowdin,
            &[true],
        )
        .err()
        .expect("mlwf is not a molecular localizer")
        .to_string();
        assert!(molecular.contains("k mesh"), "{molecular}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
