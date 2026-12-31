//! Born effective charges ($Z^*$) from variational quantum algorithms:
//! VQE, ADAPT-VQE, VASQA, and VALSQA on polar LiH (`NAO` basis, active space).
//! Verifies 1-RDM dipole derivative vs finite-field force derivative, Acoustic Sum Rule (ASR),
//! and $C_{\infty v}$ axial tensor symmetry.

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use mandacaru_quantum::born_charges::{
    born_effective_charges, QuantumBornMethod, QuantumBornRequest, QuantumSolverKind,
};
use mandacaru_quantum::model::{Measurement, ModelProblem, ProblemOptions};
use mandacaru_quantum::search::learning::data::Dataset;
use mandacaru_quantum::search::learning::training::{self, Options as TrainOptions};
use mandacaru_quantum::search::vasqa::SearchOptions;
use mandacaru_quantum::SolveOptions;
use serde_json::json;

fn lih_setup(
    ctx: &Context,
) -> (
    MolecularIntegrals,
    mandacaru_molecular::MeanField,
    mandacaru_molecular::transform::Model,
    mandacaru_quantum::QuantumProblem,
    ProblemOptions,
) {
    // Polar LiH along the z-axis (R = 3.015 Bohr ~ 1.595 Ang).
    let geometry = Geometry::new(
        vec![3, 1],
        vec![[0.0, 0.0, 0.0], [0.0, 0.0, 3.015]],
        [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.5; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":800,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    let integrals = MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None).unwrap();
    let scf_opts = ScfOptions {
        tolerance: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let mf = integrals.mean_field("rhf", [2, 2], &scf_opts).unwrap();
    assert!(mf.converged);
    // Freeze Li 1s core (orbital 0), active space: HOMO + LUMO (2e, 2o -> 4 qubits).
    let full = mf.model(&integrals).unwrap();
    let model = full.reduce(ctx, &[0], &[1, 2]).unwrap();
    let problem_opts = ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector: true,
        symmetry_sector: false,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: "fermionic".into(),
        precision: Precision::Float64,
        taper: false,
        register_free: false,
        measurement: Measurement::Qwc,
        bloch_momentum: None,
        whole_pool: None,
    };
    let problem = model.problem_with(ctx, &problem_opts).unwrap();
    (integrals, mf, model, problem, problem_opts)
}

#[test]
fn quantum_born_charges_lih_vqe_adapt_vasqa_valsqa() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let (integrals, mf, model, problem, problem_opts) = lih_setup(&ctx);

    let mut solve_opts = SolveOptions::<f64>::default();
    solve_opts.optimizer.tolerance = Some(1e-10);
    solve_opts.optimizer.max_iterations = 200;

    // 1. VQE: check both DipoleDerivative and FiniteFieldForce and compare them.
    let vqe_res = problem.solve(&solve_opts, None).unwrap();
    let req_vqe_dip = QuantumBornRequest {
        solver: QuantumSolverKind::Vqe,
        method: QuantumBornMethod::DipoleDerivative,
        displacement: 0.01,
        impose_asr: true,
        ..Default::default()
    };
    let z_vqe_dip = born_effective_charges(
        &integrals,
        &mf,
        &model,
        &problem,
        &vqe_res.indices,
        &vqe_res.parameters,
        vqe_res.state.as_slice(),
        &problem_opts,
        &solve_opts,
        &req_vqe_dip,
    )
    .unwrap();

    let req_vqe_ff = QuantumBornRequest {
        solver: QuantumSolverKind::Vqe,
        method: QuantumBornMethod::FiniteFieldForce,
        field_step: 0.001,
        impose_asr: true,
        ..Default::default()
    };
    let z_vqe_ff = born_effective_charges(
        &integrals,
        &mf,
        &model,
        &problem,
        &vqe_res.indices,
        &vqe_res.parameters,
        vqe_res.state.as_slice(),
        &problem_opts,
        &solve_opts,
        &req_vqe_ff,
    )
    .unwrap();

    // Dipole derivative vs finite-field force agreement on VQE.
    for atom in 0..2 {
        for a in 0..3 {
            for b in 0..3 {
                let diff = (z_vqe_dip.charges[atom][a][b] - z_vqe_ff.charges[atom][a][b]).abs();
                assert!(
                    diff < 3e-2,
                    "VQE Born charge mismatch atom {atom} ({a},{b}): dip={} vs ff={}",
                    z_vqe_dip.charges[atom][a][b],
                    z_vqe_ff.charges[atom][a][b]
                );
            }
        }
    }
    assert!(z_vqe_dip.sum_rule.residual < 5e-2);
    assert!(z_vqe_ff.sum_rule.residual < 5e-2);
    // Axial symmetry for diatomic along z: Z_xx == Z_yy, off-diagonals ~ 0.
    assert!((z_vqe_dip.charges[0][0][0] - z_vqe_dip.charges[0][1][1]).abs() < 1e-3);
    assert!(z_vqe_dip.charges[0][0][2].abs() < 1e-3);
    // Physical polarity: Li+ H- (transverse Z*_xx = Z*_yy = mu/R > 0.3; longitudinal Z*_zz > 0
    // is smaller due to bond-stretch charge back-transfer).
    assert!(
        z_vqe_dip.charges[0][0][0] > 0.3 && z_vqe_dip.charges[0][2][2] > 0.0,
        "Li Born tensor should be positive: {:?}",
        z_vqe_dip.charges[0]
    );
    assert!(
        z_vqe_dip.charges[1][0][0] < -0.3 && z_vqe_dip.charges[1][2][2] < 0.0,
        "H Born tensor should be negative: {:?}",
        z_vqe_dip.charges[1]
    );

    // 2. ADAPT-VQE
    let mut adapt_opts = solve_opts.clone();
    adapt_opts.adapt = true;
    adapt_opts.max_growth = 4;
    adapt_opts.gradient_tolerance = Some(1e-6);
    let adapt_res = problem.solve(&adapt_opts, None).unwrap();
    let req_adapt = QuantumBornRequest {
        solver: QuantumSolverKind::AdaptVqe,
        method: QuantumBornMethod::DipoleDerivative,
        displacement: 0.01,
        impose_asr: true,
        ..Default::default()
    };
    let z_adapt = born_effective_charges(
        &integrals,
        &mf,
        &model,
        &problem,
        &adapt_res.indices,
        &adapt_res.parameters,
        adapt_res.state.as_slice(),
        &problem_opts,
        &adapt_opts,
        &req_adapt,
    )
    .unwrap();
    assert_eq!(z_adapt.solver, "adapt-vqe");
    assert!(z_adapt.sum_rule.residual < 5e-2);
    assert!((z_adapt.charges[0][2][2] - z_vqe_dip.charges[0][2][2]).abs() < 2e-2);

    // 3. VASQA (Markov-chain ansatz search, unlearned)
    let mut search_opts = SearchOptions {
        max_steps: 8,
        max_length: 4,
        seed: 42,
        ..Default::default()
    };
    search_opts.optimizer.tolerance = Some(1e-9);
    search_opts.optimizer.max_iterations = 150;
    let vasqa_res = problem.search(&search_opts, &[], &[]).unwrap();
    let req_vasqa = QuantumBornRequest {
        solver: QuantumSolverKind::Vasqa,
        method: QuantumBornMethod::DipoleDerivative,
        displacement: 0.01,
        impose_asr: true,
        ..Default::default()
    };
    let z_vasqa = born_effective_charges(
        &integrals,
        &mf,
        &model,
        &problem,
        &vasqa_res.solution.indices,
        &vasqa_res.solution.parameters,
        vasqa_res.solution.state.as_slice(),
        &problem_opts,
        &solve_opts,
        &req_vasqa,
    )
    .unwrap();
    assert_eq!(z_vasqa.solver, "vasqa");
    assert!(z_vasqa.sum_rule.residual < 5e-2);
    assert!(z_vasqa.charges[0][0][0] > 0.3 && z_vasqa.charges[0][2][2] > 0.0);

    // 4. VALSQA (VASQA with a learned proposal model)
    let mut problems_map = serde_json::Map::new();
    problems_map.insert(
        "lih".into(),
        json!({
            "format": "mandacaru-search-problem",
            "version": 1,
            "num_qubits": 4,
            "spatial_orbitals": 2,
            "num_particles": [1, 1],
            "mapping": "jordan_wigner",
            "hamiltonian": [["ZIII", 0.3, 0.0], ["XXII", 0.2, 0.0]],
            "pool": [[["YIII", 0.0, 1.0]], [["IYII", 0.0, 1.0]], [["IIYI", 0.0, 1.0]]],
            "composition": [[3, 1], [1, 1]]
        }),
    );
    let records = vec![
        json!({"format":"mandacaru-search-edit","version":1,"move":"insert","problem_id":"lih",
               "source":[],"source_parameters":[],"source_energy":0.0,"source_gradients":[0.1,0.2,0.3],
               "operator":0,"delta_energy":-0.01,"energy":-0.01}),
        json!({"format":"mandacaru-search-edit","version":1,"move":"insert","problem_id":"lih",
               "source":[],"source_parameters":[],"source_energy":0.0,"source_gradients":[0.1,0.2,0.3],
               "operator":1,"delta_energy":-0.02,"energy":-0.02}),
        json!({"format":"mandacaru-search-edit","version":1,"move":"insert","problem_id":"lih",
               "source":[],"source_parameters":[],"source_energy":0.0,"source_gradients":[0.1,0.2,0.3],
               "operator":2,"delta_energy":-0.03,"energy":-0.03}),
    ];
    let dataset_json = json!({"problems": problems_map, "records": records}).to_string();
    let dataset = Dataset::<f64>::from_json(&ctx, &dataset_json, "molecule").unwrap();
    let train_opts = TrainOptions::<f64> {
        epochs: 2,
        ..Default::default()
    };
    let learned = training::fit(&ctx, &dataset, &train_opts).unwrap();
    let valsqa_res = problem
        .search_with_model(&search_opts, &[], &[], Some(&learned))
        .unwrap();
    let req_valsqa = QuantumBornRequest {
        solver: QuantumSolverKind::Valsqa,
        method: QuantumBornMethod::DipoleDerivative,
        displacement: 0.01,
        impose_asr: true,
        ..Default::default()
    };
    let z_valsqa = born_effective_charges(
        &integrals,
        &mf,
        &model,
        &problem,
        &valsqa_res.solution.indices,
        &valsqa_res.solution.parameters,
        valsqa_res.solution.state.as_slice(),
        &problem_opts,
        &solve_opts,
        &req_valsqa,
    )
    .unwrap();
    assert_eq!(z_valsqa.solver, "valsqa");
    assert!(z_valsqa.sum_rule.residual < 5e-2);
    assert!(z_valsqa.charges[0][0][0] > 0.3 && z_valsqa.charges[0][2][2] > 0.0);
}
