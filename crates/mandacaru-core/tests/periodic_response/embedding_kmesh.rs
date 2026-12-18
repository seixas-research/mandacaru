//! Projection-based embedding on a k mesh: one hydrogen molecule of a two-molecule cell of a
//! chain is active in the periodic host (the same site in every cell). The occupied Bloch states
//! of the 3 x 1 x 1 mesh (k = 0 and +-1/3, complex Hermitian matrices) are partitioned by periodic
//! SPADE or by maximally localized Wannier functions, the embedding potential and the Huzinaga
//! projector are formed at every k, and the embedded Kohn-Sham problem of A, solved from its core
//! guess, must return the crystal's energy. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::{solve, solve_in_precision, Cell, Solved};
use mandacaru_molecular::embedding::bloch::{KEmbedding, KPartition, KReference};
use mandacaru_molecular::embedding::Selection;
use mandacaru_periodic::wannier::{populations::AtomPartition, setup::Wannier, Options};
use nalgebra::Matrix3;
use serde_json::json;

/// Two different H2 molecules (bonds 1.4 and 1.6 Bohr) in a 12 Bohr cell, repeated along a_1.
fn chain(mesh: [usize; 3]) -> Cell {
    Cell {
        library: "lda-sr",
        symbols: vec!["H", "H", "H", "H"],
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(12., 8., 8.)),
        grid: [30, 20, 20],
        fractional: vec![
            [2.3 / 12., 0.5, 0.5],
            [3.7 / 12., 0.5, 0.5],
            [7.9 / 12., 0.5, 0.5],
            [9.5 / 12., 0.5, 0.5],
        ],
        moments: vec![0.; 4],
        spin: false,
        spinor: false,
        functional: "lda",
        mesh,
        hubbard: None,
        width: 1e-3,
    }
}

fn active_rows(solved: &Solved, atoms: &[usize]) -> Vec<bool> {
    let partition = AtomPartition::from_setup(&solved.setup).unwrap();
    let mut rows = vec![false; partition.ao_count];
    for &atom in atoms {
        for &row in &partition.atom_rows[atom] {
            rows[row] = true;
        }
    }
    rows
}

/// What every k-resolved embedding must satisfy; returns the recovery error.
fn check<R>(
    crystal: &mandacaru_periodic::Crystal<R>,
    embedding: &KEmbedding<R>,
    whole: f64,
    label: &str,
    tolerance: f64,
) -> f64
where
    R: mandacaru_periodic::real::PeriodicReal + mandacaru_molecular::real::MolecularReal,
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let report = &embedding.partition.report;
    eprintln!(
        "{label}: {} N_A {:?} N_B {:?}, max|gA S gB| {:.2e}, |gA+gB-g| {:.2e}, \
         max|P-P^+| {:.2e}, E_total - whole {:.3e}",
        report.method,
        report.n_a,
        report.n_b,
        report.overlap_residual[0],
        report.sum_residual,
        embedding.hermiticity,
        embedding.energy_total.widen() - whole
    );
    assert!(report.overlap_residual[0] < tolerance, "{label}");
    assert!(report.sum_residual < tolerance, "{label}");
    assert!(embedding.hermiticity < tolerance, "{label}");
    let state = embedding.solve(crystal, 0.1 * tolerance, 60).unwrap();
    assert!(
        state.converged,
        "{label}: embedded SCF, {} iterations",
        state.iterations
    );
    let error = state.energy.widen() - whole;
    eprintln!(
        "{label}: embedded SCF in {} iterations, recovery error {error:.3e} Ha, Tr[P_B g_A] {:.2e}",
        state.iterations,
        state.projector_residual.widen()
    );
    assert!(
        state.projector_residual.widen().abs() < tolerance,
        "{label}"
    );
    error
}

#[test]
fn embedding_kmesh_periodic_spade_recovers_the_crystal_at_non_gamma_points() {
    let solved = solve(&chain([3, 1, 1]));
    let reference = KReference::new(&solved.crystal, &solved.state).unwrap();
    assert_eq!((reference.points, reference.counts.clone()), (3, vec![2]));
    let rows = active_rows(&solved, &[0, 1]);
    let partition =
        KPartition::spade(&solved.crystal, &reference, &rows, &Selection::Auto, 0.5).unwrap();
    let report = &partition.report;
    eprintln!(
        "periodic SPADE, k = 0, 1/3, 2/3: sigma {:.4?}, gap {:.4?}",
        report.singular_values[0], report.gap
    );
    assert_eq!((report.n_a.clone(), report.n_b.clone()), (vec![1], vec![1]));
    assert!(report.gap[0] > 0.3, "{:?}", report.gap);
    let embedding = KEmbedding::new(&solved.crystal, &reference, partition).unwrap();
    // The embedding is evaluated at the crystal's own density: its total is the crystal's energy.
    let whole = solved.state.energy;
    let error = check(&solved.crystal, &embedding, whole, "SPADE 3x1x1", 1e-9);
    assert!(error.abs() < 1e-8, "{error:e}");
}

#[test]
fn embedding_kmesh_mlwf_recovers_the_crystal_at_non_gamma_points() {
    let solved = solve(&chain([3, 1, 1]));
    let reference = KReference::new(&solved.crystal, &solved.state).unwrap();
    let request = json!({
        "size": [3, 1, 1],
        "bands": [0, 1],
        "trials": [
            {"center": [3.0, 4., 4.], "orbital": "s", "label": "H2 (A)"},
            {"center": [8.7, 4., 4.], "orbital": "s", "label": "H2 (B)"},
        ],
    });
    let wannier = Wannier::build(
        solved.crystal.clone(),
        solved.state.clone(),
        solved.setup.clone(),
        &request.to_string(),
        &Options::default(),
    )
    .unwrap();
    assert!(wannier.channels[0].localized.converged);
    let partition = KPartition::mlwf(&solved.crystal, &reference, &wannier, &[0, 1]).unwrap();
    for record in &partition.report.functions[0] {
        eprintln!(
            "Wannier function: center {:.3?} Bohr, spread {:.4} Bohr^2, nearest atom {} at {:.3} Bohr, {}",
            record.center,
            record.spread,
            record.atom,
            record.distance,
            if record.active { "A" } else { "B" }
        );
    }
    assert_eq!(
        (partition.report.n_a.clone(), partition.report.n_b.clone()),
        (vec![1], vec![1])
    );
    let embedding = KEmbedding::new(&solved.crystal, &reference, partition).unwrap();
    let error = check(
        &solved.crystal,
        &embedding,
        solved.state.energy,
        "MLWF 3x1x1",
        1e-9,
    );
    assert!(error.abs() < 1e-8, "{error:e}");
}

#[test]
fn embedding_float32_kmesh_periodic_spade_recovers_the_crystal() {
    let solved = solve_in_precision(&chain([3, 1, 1]), "float32");
    let crystal = solved.crystal.converted::<f32>().unwrap();
    let state = solved.state.converted::<f32>(&solved.ctx).unwrap();
    let reference = KReference::new(&crystal, &state).unwrap();
    let rows = active_rows(&solved, &[0, 1]);
    let partition = KPartition::spade(&crystal, &reference, &rows, &Selection::Auto, 0.5).unwrap();
    assert_eq!(partition.report.n_a, vec![1]);
    let embedding = KEmbedding::new(&crystal, &reference, partition).unwrap();
    let error = check(
        &crystal,
        &embedding,
        f64::from(state.energy),
        "float32 SPADE 3x1x1",
        1e-3,
    );
    assert!(error.abs() < 2e-4, "{error:e}");
}

/// The Wannier localization of a float32 crystal runs in float32 (the periodic engine reports
/// its gauge in float64; the partition narrows it once), and so does the k-resolved embedding.
#[test]
fn embedding_float32_kmesh_mlwf_recovers_the_crystal() {
    let solved = solve_in_precision(&chain([3, 1, 1]), "float32");
    let crystal = solved.crystal.converted::<f32>().unwrap();
    let state = solved.state.converted::<f32>(&solved.ctx).unwrap();
    let reference = KReference::new(&crystal, &state).unwrap();
    let request = json!({
        "size": [3, 1, 1],
        "bands": [0, 1],
        "trials": [
            {"center": [3.0, 4., 4.], "orbital": "s", "label": "H2 (A)"},
            {"center": [8.7, 4., 4.], "orbital": "s", "label": "H2 (B)"},
        ],
    });
    let wannier = Wannier::build(
        solved.crystal.clone(),
        solved.state.clone(),
        solved.setup.clone(),
        &request.to_string(),
        &Options::default(),
    )
    .unwrap();
    assert!(wannier.channels[0].localized.converged);
    let partition = KPartition::mlwf(&crystal, &reference, &wannier, &[0, 1]).unwrap();
    assert_eq!(
        (partition.report.n_a.clone(), partition.report.n_b.clone()),
        (vec![1], vec![1])
    );
    let embedding = KEmbedding::new(&crystal, &reference, partition).unwrap();
    let error = check(
        &crystal,
        &embedding,
        f64::from(state.energy),
        "float32 MLWF 3x1x1",
        1e-3,
    );
    assert!(error.abs() < 2e-4, "{error:e}");
}
