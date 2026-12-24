//! The state file of a NAO-AE crystal: the last Fock matrices in a Parquet table. A run that loads
//! it converges at once to the same energy; the numbers of a round trip are bit-identical; a file
//! of another geometry or float type is refused.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve, Problem},
    solid::StateBlocks,
    state_file, Options,
};

const SPEC: &str = r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;

fn dimer() -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[2.3, 3., 3.], [3.7, 3., 3.]],
        cell: [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        spec: SPEC.to_string(),
        options: Options {
            functional: "lda".into(),
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

#[test]
fn a_saved_crystal_state_starts_the_next_run_at_the_converged_energy_and_round_trips_exactly() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let (first, second, third) = (
        dir.join("nao_state_a.parquet"),
        dir.join("nao_state_b.parquet"),
        dir.join("nao_state_f32.parquet"),
    );
    let mut problem = dimer();
    problem.options.save_state = Some(first.clone());
    let saved = solve::<f64>(&ctx, &problem).unwrap();
    assert!(saved.converged && !saved.fock.is_empty());
    problem.options.save_state = None;
    problem.options.load_state = Some(first.clone());
    let loaded = solve::<f64>(&ctx, &problem).unwrap();
    println!(
        "iterations {} -> {}, energy {:.10} -> {:.10}",
        saved.iterations, loaded.iterations, saved.energy, loaded.energy
    );
    assert!(loaded.converged && loaded.iterations <= 4 && loaded.iterations < saved.iterations);
    assert!((loaded.energy - saved.energy).abs() < 1e-9);
    // Bit-identical round trip: the file's numbers are the SCF's, and a copy written from them is
    // the same file.
    let identity = mandacaru_parquet::read_metadata(&ctx, &first)
        .unwrap()
        .metadata["identity"]
        .clone();
    let blocks = state_file::load(&ctx, &first, &identity).unwrap();
    assert!(matches!(blocks, StateBlocks::F64(_)));
    assert_eq!(blocks, saved.fock);
    state_file::save(&ctx, &second, &identity, &blocks).unwrap();
    assert_eq!(
        std::fs::read(&first).unwrap(),
        std::fs::read(&second).unwrap()
    );
    // Another geometry, or another float type, is another problem.
    let mut moved = problem.clone();
    moved.positions[1][0] += 0.1;
    let error = solve::<f64>(&ctx, &moved).unwrap_err().to_string();
    assert!(error.contains("another problem"), "{error}");
    let error = solve::<f32>(&ctx, &problem).unwrap_err().to_string();
    assert!(error.contains("another problem"), "{error}");
    // The float32 state round-trips on its own.
    problem.options.load_state = None;
    problem.options.save_state = Some(third.clone());
    let single = solve::<f32>(&ctx, &problem).unwrap();
    problem.options.save_state = None;
    problem.options.load_state = Some(third.clone());
    let again = solve::<f32>(&ctx, &problem).unwrap();
    println!(
        "float32 iterations {} -> {}",
        single.iterations, again.iterations
    );
    assert!(matches!(single.fock, StateBlocks::F32(_)));
    let file = mandacaru_parquet::read_metadata(&ctx, &third).unwrap();
    assert_eq!(file.columns[0].1, mandacaru_parquet::ColumnKind::Float);
    assert!(again.iterations < single.iterations && (again.energy - single.energy).abs() < 1e-4);
    for path in [first, second, third] {
        std::fs::remove_file(path).unwrap();
    }
}
