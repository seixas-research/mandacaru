//! A spinor Hamiltonian that comes from outside the SCF: an operator handed over, or a file. Its
//! spin slots are not spins, so it must build a spinor problem (total electron number, the
//! spin-orbit pool) and never a per-spin one. A file records the fact (schema version 2); a
//! version-1 file, or an operator, that mixes the slots is refused by name in a per-spin sector.
//! The oracle of every energy is the exact diagonalization of the same qubit Hamiltonian in the
//! total-number sector (a dense matrix and `math::linalg::eigen`).

use mandacaru_algebra::{Encoding, Operator};
use mandacaru_core::persistence::ModelDocument;
use mandacaru_core::{persistence::Document, persistence::HAMILTONIAN};
use mandacaru_math::{linalg::eigen, Context, Error, C64};
use mandacaru_molecular::transform::Model;
use mandacaru_parquet::Codec;
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{optimizer, QuantumProblem, SolveOptions, Space};
use nalgebra::DMatrix;
use std::path::PathBuf;

fn context() -> Context {
    Context::new(Some(1), 256 << 20).unwrap()
}

/// A scratch folder named for the test, emptied when it goes out of scope.
struct Folder(PathBuf);
impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru-spinor-files-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Six spinors (m = 3), three electrons, a complex Hermitian one-body part that couples every pair
/// of slots, and a two-body part `sum_k L_k[p,r] L_k[q,s]` with Hermitian `L_k`: the operator is
/// Hermitian and conserves the electron count only.
fn spinor_model(ctx: &Context) -> Model {
    let n = 6;
    let mut one = ctx.allocate::<C64>(n * n).unwrap();
    for p in 0..n {
        one.as_mut_slice()[p * n + p] = C64::new(0.3 * p as f64 - 0.5, 0.);
        for q in p + 1..n {
            let value = C64::new(0.05 * (1. + 0.3 * (p + q) as f64), 0.04 * (q - p) as f64);
            one.as_mut_slice()[p * n + q] = value;
            one.as_mut_slice()[q * n + p] = value.conj();
        }
    }
    let hermitian = |scale: f64, phase: f64| {
        let mut l = vec![C64::default(); n * n];
        for p in 0..n {
            l[p * n + p] = C64::new(scale * (1. + 0.1 * p as f64), 0.);
            for q in p + 1..n {
                let value = C64::new(
                    scale * 0.4 / (1. + (q - p) as f64),
                    phase * 0.1 * (p + q) as f64,
                );
                l[p * n + q] = value;
                l[q * n + p] = value.conj();
            }
        }
        l
    };
    let factors = [hermitian(0.18, 0.2), hermitian(0.1, -0.35)];
    let mut two = ctx.allocate::<C64>(n * n * n * n).unwrap();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two.as_mut_slice()[((p * n + q) * n + r) * n + s] =
                        factors.iter().map(|l| l[p * n + r] * l[q * n + s]).sum();
                }
            }
        }
    }
    Model::new(ctx, 3, [2, 1], one, two, 0.7, true).unwrap()
}

fn collinear_operator(ctx: &Context) -> Operator {
    Operator::new(
        ctx,
        4,
        &[
            ("ZIII".to_string(), C64::new(0.3, 0.)),
            ("IIZI".to_string(), C64::new(0.1, 0.)),
            ("ZZII".to_string(), C64::new(0.05, 0.)),
        ],
    )
    .unwrap()
}

/// The lowest eigenvalue of the dense matrix of a problem in its own sector.
fn exact_ground(problem: &QuantumProblem) -> f64 {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.iter().copied().fold(f64::INFINITY, f64::min)
}

fn unsupported(error: Error) -> String {
    match error {
        Error::Unsupported(message) => message,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

fn adapt_energy(problem: &QuantumProblem) -> f64 {
    let options = SolveOptions {
        adapt: true,
        max_growth: 80,
        gradient_tolerance: Some(1e-8),
        optimizer: optimizer::Options {
            tolerance: Some(1e-11),
            ..Default::default()
        },
        ..Default::default()
    };
    problem.solve(&options, None).unwrap().energy
}

#[test]
fn a_spinor_model_survives_its_file_in_both_formats() {
    let ctx = context();
    let folder = Folder::new("round-trip");
    let model = spinor_model(&ctx);
    let original = model
        .problem_in(&ctx, "jordan_wigner", Space::Sector, true, true)
        .unwrap();
    assert!(original.total_number);
    let json = folder.file("spinor.json");
    let parquet = folder.file("spinor.parquet");
    model.save(&ctx, &json, "jordan_wigner").unwrap();
    model
        .save_parquet(&ctx, &parquet, "jordan_wigner", Codec::Zstd)
        .unwrap();
    for path in [&json, &parquet] {
        let document = Document::read(&ctx, path, HAMILTONIAN).unwrap();
        assert!(document.spinor(), "{path:?}");
        assert_eq!(document.payload()["version"], 2, "{path:?}");
        let loaded = document.problem(&ctx, true, true, true).unwrap();
        assert!(loaded.total_number, "{path:?}");
        assert_eq!(loaded.pool_name, "spin-orbit");
        assert_eq!(
            loaded.basis.as_ref().unwrap().len(),
            20,
            "C(6, 3) determinants"
        );
        assert_eq!(loaded.hamiltonian.labels(), original.hamiltonian.labels());
        assert_eq!(exact_ground(&loaded), exact_ground(&original), "{path:?}");
    }
}

#[test]
fn a_file_without_a_spinor_model_stays_schema_one() {
    let ctx = context();
    let folder = Folder::new("collinear-file");
    let operator = collinear_operator(&ctx);
    let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    let problem =
        QuantumProblem::new_in(&ctx, encoding, operator, Space::Sector, false, true).unwrap();
    assert!(!problem.total_number);
    let path = folder.file("collinear.json");
    let payload = serde_json::json!({
        "format": HAMILTONIAN, "version": 1, "num_qubits": 4, "mapping": "jordan_wigner",
        "num_particles": [1, 1], "n_spatial_orbitals": 2, "metadata": {"energy_unit": "Ha"},
        "terms": [["ZIII", 0.3, 0.0]]
    });
    let document = Document::from_value(&ctx, payload, HAMILTONIAN).unwrap();
    document.save(&path).unwrap();
    let loaded = Document::read(&ctx, &path, HAMILTONIAN).unwrap();
    assert!(!loaded.spinor());
    assert!(
        !loaded
            .problem::<f64>(&ctx, true, false, true)
            .unwrap()
            .total_number
    );
}

#[test]
fn a_spinor_flag_and_schema_two_come_together() {
    let ctx = context();
    let payload = serde_json::json!({
        "format": HAMILTONIAN, "version": 1, "num_qubits": 4, "mapping": "jordan_wigner",
        "num_particles": [1, 1], "n_spatial_orbitals": 2,
        "metadata": {"energy_unit": "Ha", "spinor": true}, "terms": [["ZIII", 0.3, 0.0]]
    });
    let message = Document::from_value(&ctx, payload, HAMILTONIAN)
        .err()
        .expect("a version-1 spinor file is refused")
        .to_string();
    assert!(message.contains("schema version 2"), "{message}");
    let unflagged = serde_json::json!({
        "format": HAMILTONIAN, "version": 2, "num_qubits": 4, "mapping": "jordan_wigner",
        "num_particles": [1, 1], "n_spatial_orbitals": 2,
        "metadata": {"energy_unit": "Ha"}, "terms": [["ZIII", 0.3, 0.0]]
    });
    let message = Document::from_value(&ctx, unflagged, HAMILTONIAN)
        .err()
        .expect("a version-2 file with no spinor flag is refused")
        .to_string();
    assert!(message.contains("schema version 2"), "{message}");
}

#[test]
fn a_per_spin_file_that_mixes_the_spin_slots_is_refused_by_name() {
    let ctx = context();
    let folder = Folder::new("old-spinor-file");
    let model = spinor_model(&ctx);
    let mut value = model
        .document(&ctx, "jordan_wigner")
        .unwrap()
        .payload()
        .clone();
    value["version"] = 1.into();
    value["metadata"].as_object_mut().unwrap().remove("spinor");
    let path = folder.file("old.json");
    Document::from_value(&ctx, value, HAMILTONIAN)
        .unwrap()
        .save(&path)
        .unwrap();
    let old = Document::read(&ctx, &path, HAMILTONIAN).unwrap();
    let message = unsupported(old.problem::<f64>(&ctx, true, false, true).err().unwrap());
    assert!(message.contains("mixes alpha and beta"), "{message}");
}

#[test]
fn an_operator_that_mixes_the_slots_builds_a_spinor_problem_and_a_collinear_one_does_not() {
    let ctx = context();
    let model = spinor_model(&ctx);
    let encoding = || Encoding::new("jordan_wigner", 6, [2, 1]).unwrap();
    let mixed = model.operator(&ctx, "jordan_wigner").unwrap();
    assert!(QuantumProblem::spin_mixed(&ctx, &encoding(), &mixed).unwrap());
    let problem = QuantumProblem::from_operator_in(
        &ctx,
        encoding(),
        mixed.copy_into(&ctx).unwrap(),
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    assert!(problem.total_number);
    assert_eq!(problem.pool_name, "spin-orbit");
    let message = unsupported(
        QuantumProblem::new_in(&ctx, encoding(), mixed, Space::Sector, false, true)
            .err()
            .unwrap(),
    );
    assert!(message.contains("mixes alpha and beta"), "{message}");
    let collinear_encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    let collinear = collinear_operator(&ctx);
    assert!(!QuantumProblem::spin_mixed(&ctx, &collinear_encoding, &collinear).unwrap());
    let kept = QuantumProblem::from_operator_in(
        &ctx,
        collinear_encoding,
        collinear,
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    assert!(!kept.total_number);
    assert_eq!(kept.pool_name, "fermionic");
}

#[test]
fn adapt_vqe_on_a_loaded_spinor_model_reaches_the_exact_ground_state() {
    let ctx = context();
    let folder = Folder::new("adapt");
    let model = spinor_model(&ctx);
    let path = folder.file("spinor.parquet");
    model
        .save_parquet(&ctx, &path, "jordan_wigner", Codec::Zstd)
        .unwrap();
    let loaded = Document::read(&ctx, &path, HAMILTONIAN)
        .unwrap()
        .problem(&ctx, true, true, true)
        .unwrap();
    let exact = exact_ground(&loaded);
    let miss = adapt_energy(&loaded) - exact;
    println!("ADAPT-VQE on the loaded spinor model: {exact:.12} Ha, miss {miss:.2e}");
    assert!(miss > -1e-9 && miss < 1e-6, "miss {miss:.3e} Ha");
}

/// Subspace ADAPT on the generalized spin-orbit pool, from references of the total-number sector
/// (twenty determinants of three electrons in six spinors), reaches the three lowest exact levels
/// of the spinor model.
#[test]
fn subspace_adapt_on_a_spinor_model_reaches_its_lowest_exact_levels() {
    let ctx = context();
    let mut problem = spinor_model(&ctx)
        .problem_in(&ctx, "jordan_wigner", Space::Sector, true, true)
        .unwrap();
    problem.use_pool("spin-orbit-generalized", true).unwrap();
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (mut levels, _) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.sort_by(f64::total_cmp);
    let options = SolveOptions {
        adapt: true,
        max_growth: 120,
        gradient_tolerance: Some(1e-9),
        optimizer: optimizer::Options {
            tolerance: Some(1e-12),
            ..Default::default()
        },
        ..Default::default()
    };
    let roots = problem
        .solve_subspace(&options, &[3., 2., 1.], None)
        .unwrap();
    let misses: Vec<f64> = roots
        .energies
        .iter()
        .zip(&levels)
        .map(|(root, level)| root - level)
        .collect();
    println!(
        "subspace ADAPT on the spinor model: levels {:?}, misses {misses:?}, {} operators",
        &levels[..3],
        roots.indices.len()
    );
    assert!(misses.iter().all(|m| m.abs() < 1e-7), "{misses:?}");
}
