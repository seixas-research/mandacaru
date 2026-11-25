//! Active spaces and a frozen core of a spinor (generalized Hartree-Fock) reference, by Kramers
//! pairs, on HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on):
//!
//! * the reference determinant of the reduced model has the energy of the self-consistent field;
//! * the exact ground state of the reduced model is the lowest level of the full model's
//!   Hamiltonian restricted to the determinants that have the core filled (an independent oracle,
//!   built from the full model's own matrix, not from the reduction);
//! * the analytic force of the exact state of a model with a frozen core against the central
//!   difference of the reconverged exact energy.
mod paw_molecular_support;

use mandacaru_core::{
    math::linalg::eigen,
    molecular::{response, MeanField, MolecularIntegrals, ScfOptions},
    paw::molecular::Arrays,
    quantum::{QuantumProblem, C64},
    Context, Geometry, LengthUnit,
};
use nalgebra::DMatrix;
use paw_molecular_support::{analytic_shells, molecule_with};

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const POSITIONS: [[f64; 3]; 2] = [[0.03, -0.02, 0.01], [0.21, 0.14, 2.75]];

fn hbr(ctx: &Context, positions: &[[f64; 3]; 2]) -> MolecularIntegrals {
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join("pbe-fr")
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    molecule_with(
        ctx,
        &[35, 1],
        positions,
        12.,
        0.5,
        (
            vec![
                serde_json::json!({ "file": file("Br") }),
                serde_json::json!({ "file": file("H") }),
            ],
            vec![0, 1],
            Arrays::new(),
        ),
        "raw",
        &analytic_shells(&[0, 1]),
        &[("spin_orbit", serde_json::json!(true))],
    )
}

fn converge(base: &MolecularIntegrals, particles: [usize; 2]) -> MeanField {
    let options = ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    };
    let state = base.mean_field("ghf", particles, &options).unwrap();
    assert!(state.converged, "GHF {particles:?}");
    state
}

fn moved(base: &MolecularIntegrals, atom: usize, axis: usize, step: f64) -> MolecularIntegrals {
    let mut positions = base.geometry.positions().to_vec();
    positions[atom][axis] += step;
    let geometry = Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )
    .unwrap();
    base.at_geometry(geometry).unwrap()
}

/// The dense matrix of a problem and the occupation bit strings of its sector.
fn dense(problem: &QuantumProblem) -> (DMatrix<C64>, Vec<u64>) {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    (
        DMatrix::from_row_slice(d, d, dense.as_slice()),
        basis.indices.as_slice().to_vec(),
    )
}

fn lowest(matrix: DMatrix<C64>) -> (f64, Vec<C64>) {
    let (levels, vectors) = eigen(matrix).unwrap();
    let k = (0..levels.len())
        .min_by(|&a, &b| levels[a].partial_cmp(&levels[b]).unwrap())
        .unwrap();
    (levels[k], vectors.column(k).iter().copied().collect())
}

/// `<psi|H|psi>` of the reference determinant (the first state of `prepare_state`).
fn reference_energy(problem: &QuantumProblem) -> f64 {
    let (matrix, _) = dense(problem);
    let state = problem.prepare_state(&[], &[], true).unwrap();
    let psi = nalgebra::DVector::from_column_slice(state.complex128().unwrap());
    (psi.adjoint() * &matrix * &psi)[(0, 0)].re
}

const FROZEN_CORE: &str = r#"{"frozen":[0],"orbitals":[1,2,3,4]}"#;

#[test]
#[ignore = "slow: 127 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_active_space -- --ignored --exact a_frozen_kramers_pair_is_the_hamiltonian_restricted_to_the_filled_core"]
fn a_frozen_kramers_pair_is_the_hamiltonian_restricted_to_the_filled_core() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge(&base, [2, 2]);
        let m = base.m();
        let n = 2 * m;
        // The full model's matrix (16 spinors, 4 electrons: 1820 determinants).
        let full = state.model(&base).unwrap();
        let (matrix, strings) = dense(
            &full
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap(),
        );
        // The determinants with the core pair (slots 0 and m) filled and the deleted pairs
        // (5 to 7: slots k and m + k) empty; mode `j` is bit `n - 1 - j`.
        let bit = |slot: usize| 1u64 << (n - 1 - slot);
        let deleted: u64 = (5..m).map(|k| bit(k) | bit(m + k)).sum();
        let keep: Vec<usize> = (0..strings.len())
            .filter(|&i| {
                strings[i] & (bit(0) | bit(m)) == (bit(0) | bit(m)) && strings[i] & deleted == 0
            })
            .collect();
        let block = DMatrix::from_fn(keep.len(), keep.len(), |a, b| matrix[(keep[a], keep[b])]);
        let (oracle, _) = lowest(block);
        // The reduction.
        let model = state.active_model(&base, FROZEN_CORE).unwrap();
        assert_eq!(model.frozen_indices, vec![0, m]);
        assert_eq!(model.orbital_indices.len(), 8);
        assert_eq!(model.particles, [1, 1]);
        let problem = model
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let (reduced, _) = lowest(dense(&problem).0);
        let miss = (reduced - oracle).abs();
        eprintln!(
            "frozen pair 0, active pairs 1-4: reduced exact {reduced:.12} Ha, full model restricted to the filled core {oracle:.12} Ha, miss {miss:.2e}"
        );
        assert!(miss < 1e-10, "{miss:e}");
        // The reference determinant of the reduced model is the SCF state.
        let scf = state.electronic_energy + base.nuclear;
        let reference = reference_energy(&problem);
        eprintln!("reference determinant {reference:.12} Ha, SCF {scf:.12} Ha");
        assert!(
            (reference - scf).abs() < 1e-9,
            "{}",
            (reference - scf).abs()
        );
        // Nothing frozen and every pair active is the full model.
        let all = state.active_model(&base, r#"{"orbitals":8}"#).unwrap();
        let (everything, _) = lowest(
            dense(
                &all.problem(&ctx, "jordan_wigner", true, true, true)
                    .unwrap(),
            )
            .0,
        );
        let (whole, _) = lowest(matrix);
        assert!(
            (everything - whole).abs() < 1e-10,
            "{:e}",
            (everything - whole).abs()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn hbr_minimal(ctx: &Context, positions: &[[f64; 3]; 2]) -> MolecularIntegrals {
    use mandacaru_core::{
        math::{storage::Precision, SpatialGrid},
        paw::molecular::build,
    };
    use paw_molecular_support::table;
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join("pbe-fr")
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    let geometry = Geometry::new(
        vec![35, 1],
        positions.to_vec(),
        [[9.5, 0., 0.], [0., 9.5, 0.], [0., 0., 9.5]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.6; 3], false, false).unwrap();
    let mut arrays = Arrays::new();
    let sp_shells = analytic_shells(&[0, 1]);
    let s_shells = analytic_shells(&[0]);
    let mut basis = Vec::new();
    for (atom, shells) in [(0usize, &sp_shells), (1usize, &s_shells)] {
        for (l, radii, values) in shells {
            let r = table(ctx, &mut arrays, radii);
            let v = table(ctx, &mut arrays, values);
            for m in -(*l as i32)..=*l as i32 {
                basis.push(serde_json::json!({
                    "atom": atom, "l": l, "m": m, "r": r, "values": v
                }));
            }
        }
    }
    let metadata = serde_json::json!({
        "format": "molecular-paw-input",
        "version": 1,
        "length_unit": "bohr",
        "energy_unit": "Ha",
        "projector_basis": "raw",
        "atoms": [0, 1],
        "species": [
            { "file": file("Br") },
            { "file": file("H") },
        ],
        "basis": basis,
        "spin_orbit": true,
    });
    build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap()
}

/// The exact ground state of the active model with a frozen pair: its force against the central
/// difference of the reconverged exact energy (the active model rebuilt at each displaced
/// geometry). The exact state is invariant inside each class of spinors but not under the
/// rotations between the core, the active and the deleted ones, which the response follows.
#[test]
#[ignore = "slow: 31 s (measured 2026-11-24 in release-test); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_active_space -- --ignored --exact the_force_of_an_exact_state_with_a_frozen_kramers_pair_is_the_finite_difference"]
fn the_force_of_an_exact_state_with_a_frozen_kramers_pair_is_the_finite_difference() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr_minimal(&ctx, &POSITIONS);
        let exact = |integrals: &MolecularIntegrals, state: &MeanField| {
            let model = state.active_model(integrals, FROZEN_CORE).unwrap();
            let problem = model
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap();
            let (energy, psi) = lowest(dense(&problem).0);
            (energy, psi, model, problem)
        };
        let state = converge(&base, [2, 2]);
        let (energy, psi, model, problem) = exact(&base, &state);
        let analytic = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            &psi,
            &response::Options::default(),
        )
        .unwrap();
        assert!((analytic.energy - energy).abs() < 1e-9);
        let mut worst = 0f64;
        for (atom, axis) in [(1usize, 0usize)] {
            let steps = [2e-3, 1e-3];
            let central: Vec<f64> = steps
                .iter()
                .map(|&h| {
                    let at = |sign: f64| {
                        let displaced = moved(&base, atom, axis, sign * h);
                        let relaxed = converge(&displaced, [2, 2]);
                        exact(&displaced, &relaxed).0
                    };
                    (at(1.) - at(-1.)) / (2. * h)
                })
                .collect();
            let oracle = (4. * central[1] - central[0]) / 3.;
            let value = analytic.gradient.as_slice()[3 * atom + axis];
            let miss = (value - oracle).abs() * TO_EV;
            eprintln!(
                "frozen pair, atom {atom} axis {axis}: analytic {value:+.12e}, oracle {oracle:+.12e}, miss {miss:.2e} eV/A (stationarity {:.2e}, CPHF {:.2e})",
                analytic.reference_stationarity, analytic.cphf_residual
            );
            worst = worst.max(miss);
        }
        assert!(worst < 1e-6, "worst miss {worst:.2e} eV/A");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Without spin-orbit coupling a linear molecule's pi spinors are four-fold degenerate (two pairs):
/// an active space that keeps one of the two pairs cuts the group and is refused by name, the one
/// that keeps both is built.
#[test]
fn an_active_space_that_cuts_a_degenerate_group_of_spinors_is_refused_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = paw_molecular_support::integrals(&ctx, &[[0., 0., -0.8], [0., 0., 0.8]], "dual");
        let options = ScfOptions {
            tolerance: 1e-10,
            max_iterations: 300,
            ..Default::default()
        };
        let state = base.mean_field("ghf", [1, 1], &options).unwrap();
        assert!(state.converged);
        let n = 2 * base.m();
        let groups =
            mandacaru_core::molecular::frame::clusters(&state.energies[0], &[(0..n).collect()])
                .unwrap();
        let group = groups
            .iter()
            .find(|g| g.len() > 2)
            .expect("a four-fold degenerate group of spinors");
        let (first, second) = (group[0] / 2, group[group.len() - 1] / 2);
        assert_ne!(first, second);
        let cut = format!(r#"{{"orbitals":[0,{first}]}}"#);
        match state.active_model(&base, &cut) {
            Err(mandacaru_core::Error::Unsupported(message)) => {
                eprintln!("{message}");
                assert!(message.contains("degenerate group of spinors"), "{message}");
            }
            Err(other) => panic!("expected a refusal by name, got {other:?}"),
            Ok(_) => panic!("a cut through a degenerate group was built"),
        }
        let whole: Vec<usize> = (0..=second).collect();
        let kept = state
            .active_model(&base, &format!(r#"{{"orbitals":{whole:?}}}"#))
            .unwrap();
        assert_eq!(kept.orbital_indices.len(), 2 * whole.len());
        for key in [
            r#"{"method":"mp2"}"#,
            r#"{"threshold":0.001}"#,
            r#"{"symmetry":true}"#,
            r#"{"correlating_pairs":true}"#,
        ] {
            match state.active_model(&base, key) {
                Err(mandacaru_core::Error::Unsupported(message)) => {
                    assert!(message.contains("spinor"), "{key}: {message}")
                }
                other => panic!(
                    "{key}: expected a refusal by name, got {:?}",
                    other.map(|_| ())
                ),
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
