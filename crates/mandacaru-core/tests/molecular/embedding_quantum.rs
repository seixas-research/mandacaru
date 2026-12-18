//! The active subsystem of an embedding solved by the quantum methods: VQE (a fixed ansatz over
//! the whole pool), ADAPT-VQE, VASQA and VALSQA, on the Hamiltonian of A in B. The checks are
//! the ones a variational energy owes: never below the exact energy of the model (diagonalized
//! here in its particle sector), never above its reference determinant, and the correlated
//! energy near the whole system's Kohn-Sham energy. The energies are printed.
use crate::embedding_water::{doublet, hydrogen_bond};
use crate::point_group_support::adapt_options;
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::embedding::{
    ActiveOptions, EmbeddedHamiltonian, Embedding, EmbeddingOptions,
};
use mandacaru_molecular::ScfOptions;
use mandacaru_quantum::{
    model::ProblemOptions,
    optimizer::{Method as Optimizer, Options},
    search::learning::{
        data::{EditDataset, EditKind},
        training::{fit_edit_model, Model as Proposals},
    },
    search::vasqa::SearchOptions,
    ModelProblem, QuantumProblem, SolveOptions,
};
use nalgebra::DMatrix;

pub(super) fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    }
}

/// The lowest eigenvalue of the block of the dense Hamiltonian of `problem` that the reference
/// determinant is connected to (the determinants a chain of nonzero elements reaches: the
/// symmetry sector of the reference, with the particle numbers fixed by the basis), and the size
/// of that block.
pub(super) fn reference_block_lowest(problem: &QuantumProblem) -> (f64, usize) {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    let h = DMatrix::<C64>::from_row_slice(d, d, dense.as_slice());
    let mut member = vec![false; d];
    let mut stack = vec![basis.reference];
    member[basis.reference] = true;
    while let Some(i) = stack.pop() {
        for j in 0..d {
            if !member[j] && h[(i, j)].norm() > 1e-9 {
                member[j] = true;
                stack.push(j);
            }
        }
    }
    let rows: Vec<usize> = (0..d).filter(|&i| member[i]).collect();
    let block = DMatrix::<C64>::from_fn(rows.len(), rows.len(), |a, b| h[(rows[a], rows[b])]);
    let (levels, _) = eigen(block).unwrap();
    (levels.into_iter().fold(f64::INFINITY, f64::min), rows.len())
}

/// Every block of the dense Hamiltonian (the determinants a chain of nonzero elements joins):
/// its size, its lowest eigenvalue, the two halves' electron counts of its first determinant
/// (the register's low and high halves) and whether it holds the reference.
pub(super) fn blocks_of(problem: &QuantumProblem) -> Vec<(usize, f64, (u32, u32), bool)> {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    let h = DMatrix::<C64>::from_row_slice(d, d, dense.as_slice());
    let half = basis.n / 2;
    let mut seen = vec![false; d];
    let mut out = Vec::new();
    for start in 0..d {
        if seen[start] {
            continue;
        }
        let mut rows = vec![start];
        seen[start] = true;
        let mut at = 0;
        while at < rows.len() {
            let i = rows[at];
            at += 1;
            for j in 0..d {
                if !seen[j] && h[(i, j)].norm() > 1e-9 {
                    seen[j] = true;
                    rows.push(j);
                }
            }
        }
        let block = DMatrix::<C64>::from_fn(rows.len(), rows.len(), |a, b| h[(rows[a], rows[b])]);
        let (levels, _) = eigen(block).unwrap();
        let bits = basis.indices.as_slice()[start];
        let low = (bits & ((1u64 << half) - 1)).count_ones();
        let high = (bits >> half).count_ones();
        out.push((
            rows.len(),
            levels.into_iter().fold(f64::INFINITY, f64::min),
            (low, high),
            rows.contains(&basis.reference),
        ));
    }
    out
}

/// The lowest eigenvalue of the dense Hamiltonian of `problem` among the determinants with the
/// reference's electron count in each half of the register (alpha and beta): the sector the
/// calculation is about. The basis holds the whole particle-number sector, and an embedded
/// open shell's Hamiltonian is not symmetric under the exchange of the spins (its alpha and beta
/// orbitals and embedding potentials differ), so the lowest eigenvalue of the whole basis can lie
/// in the spin-flipped sector, which the system is not in.
pub(super) fn exact(problem: &QuantumProblem) -> f64 {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let basis = problem.basis.as_ref().unwrap();
    let d = basis.len();
    let half = basis.n / 2;
    let halves = |bits: u64| {
        (
            (bits & ((1u64 << half) - 1)).count_ones(),
            (bits >> half).count_ones(),
        )
    };
    let wanted = halves(basis.indices.as_slice()[basis.reference]);
    let rows: Vec<usize> = (0..d)
        .filter(|&i| halves(basis.indices.as_slice()[i]) == wanted)
        .collect();
    let h = DMatrix::<C64>::from_row_slice(d, d, dense.as_slice());
    let block = DMatrix::<C64>::from_fn(rows.len(), rows.len(), |a, b| h[(rows[a], rows[b])]);
    let (levels, _) = eigen(block).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

/// The lowest eigenvalue of the whole basis (every sector of the particle number).
pub(super) fn exact_any_sector(problem: &QuantumProblem) -> f64 {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

fn growth(adapt: bool, steps: usize) -> SolveOptions {
    SolveOptions {
        adapt,
        max_growth: steps,
        gradient_tolerance: Some(1e-5),
        optimizer: Options {
            method: Optimizer::Bfgs,
            tolerance: Some(1e-10),
            max_iterations: 300,
            max_evaluations: 20000,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Every solver on the Hamiltonian `built`, with the checks and the printed energies. `whole` is
/// the Kohn-Sham energy of the whole system.
pub(super) fn solve_everything(
    ctx: &Context,
    label: &str,
    built: &EmbeddedHamiltonian<f64>,
    pool: &str,
    whole: f64,
) {
    let report = &built.report;
    assert!(
        report.projector_residual < 1e-8,
        "{label}: Huzinaga residual {:e}",
        report.projector_residual
    );
    let options = ProblemOptions {
        pool: pool.into(),
        dense: true,
        ..adapt_options()
    };
    let problem = built.model.problem_with(ctx, &options).unwrap();
    let fci = exact(&problem);
    let reference = report.reference_energy;
    let tolerance = 1e-8;
    assert!(
        fci <= reference + tolerance,
        "{label}: {fci} above {reference}"
    );
    let in_range = |name: &str, energy: f64| {
        assert!(
            energy >= fci - tolerance && energy <= reference + tolerance,
            "{label} {name}: {energy} outside [{fci}, {reference}]"
        );
    };
    let vqe = problem.solve(&growth(false, 0), None).unwrap();
    in_range("VQE", vqe.energy);
    let adapt = problem.solve(&growth(true, 12), None).unwrap();
    in_range("ADAPT-VQE", adapt.energy);
    let vasqa_options = SearchOptions {
        max_steps: 20,
        max_length: 4,
        move_weights: [1., 0.5, 0.5],
        temperatures: [0.02, 0.0005],
        screen_insertions: 4,
        record: true,
        seed: 4,
        ..Default::default()
    };
    let vasqa = problem.search(&vasqa_options, &[], &[]).unwrap();
    in_range("VASQA", vasqa.best_energy);
    // VALSQA: the proposal model learned from the VASQA record, then the same search driven by it.
    let records: Vec<_> = vasqa
        .records
        .iter()
        .cloned()
        .map(|mut step| {
            step["problem_id"] = serde_json::json!("p0");
            step["format"] = serde_json::json!("mandacaru-search-edit");
            step["version"] = serde_json::json!(1);
            step
        })
        .collect();
    let meta = serde_json::json!({
        "format": "mandacaru-search-problem",
        "version": 1,
        "num_qubits": problem.hamiltonian.n,
        "spatial_orbitals": problem.encoding.modes / 2,
        "num_particles": problem.encoding.particles,
        "mapping": "jordan_wigner",
        "hamiltonian": problem.hamiltonian.labels().into_iter()
            .map(|(l, c)| serde_json::json!([l, c.re, c.im])).collect::<Vec<_>>(),
        "pool": problem.pool.iter().map(|g| g.operator.labels().into_iter()
            .map(|(l, c)| serde_json::json!([l, c.re, c.im])).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "composition": [[1, 1]],
    });
    let payload = serde_json::json!({"problems": {"p0": meta}, "records": records}).to_string();
    let data = EditDataset::from_json(
        ctx,
        &payload,
        "molecule",
        &[EditKind::Insert, EditKind::Delete, EditKind::Replace],
    )
    .unwrap();
    let trained = Proposals::from_edit(fit_edit_model(&data, 1e-2).unwrap(), 0.2).unwrap();
    let valsqa = problem
        .search_with_model(&vasqa_options, &[], &[], Some(&trained))
        .unwrap();
    in_range("VALSQA", valsqa.best_energy);
    eprintln!(
        "{label}: whole Kohn-Sham {whole:.8}, reference {reference:.8}, exact {fci:.8}, VQE {:.8}, \
         ADAPT-VQE {:.8} ({} operators), VASQA {:.8}, VALSQA {:.8}; correlation {:.3e}; Huzinaga \
         residual {:.2e}; {} qubits",
        vqe.energy,
        adapt.energy,
        adapt.indices.len(),
        vasqa.best_energy,
        valsqa.best_energy,
        fci - reference,
        report.projector_residual,
        problem.hamiltonian.n,
    );
    // The embedded energy stays near the Kohn-Sham one: the wavefunction treats A with exact
    // exchange and its correlation, the functional the rest.
    assert!((fci - whole).abs() < 0.5, "{label}: {fci} against {whole}");
    // A correlated solver finds the correlation the reference lacks.
    assert!(
        adapt.energy < reference - 1e-6,
        "{label}: ADAPT-VQE found no correlation"
    );
}

fn embed_and_build(
    integrals: &mandacaru_molecular::MolecularIntegrals,
    embedding: &Embedding<f64>,
    active: ActiveOptions,
) -> EmbeddedHamiltonian<f64> {
    let state = embedding.solve_embedded(integrals, &tight()).unwrap();
    assert!(state.converged);
    embedding.hamiltonian(integrals, &state, &active).unwrap()
}

#[test]
fn embedding_water_dimer_active_water_solved_by_every_quantum_method() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, true);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1, 5]))
            .unwrap();
        let built = embed_and_build(
            &integrals,
            &embedding,
            ActiveOptions {
                frozen: 2,
                active_orbitals: Some(4),
                buffer: None,
            },
        );
        assert_eq!(built.report.carrier, "spin-free");
        assert_eq!(built.model.particles, [2, 2]);
        solve_everything(&ctx, "water dimer", &built, "fermionic", whole);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_hydroxyl_in_water_active_radical_unrestricted_solved_by_every_quantum_method() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, state) = doublet(&ctx);
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let built = embed_and_build(
            &integrals,
            &embedding,
            ActiveOptions {
                frozen: 2,
                active_orbitals: Some(4),
                buffer: None,
            },
        );
        assert_eq!(built.report.carrier, "spin-blocked");
        assert_eq!(built.model.particles, [2, 1]);
        solve_everything(&ctx, "OH in H2O (UKS)", &built, "spin-orbit", whole);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_hydroxyl_in_water_active_radical_restricted_open_shell_solved_by_every_quantum_method()
{
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, false);
        let roks = integrals
            .restricted_open_shell("lda", particles, &tight())
            .unwrap();
        let whole = roks.energy + integrals.nuclear;
        let embedding = integrals
            .embed_roks(&roks, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let built = embed_and_build(
            &integrals,
            &embedding,
            ActiveOptions {
                frozen: 2,
                active_orbitals: Some(4),
                buffer: None,
            },
        );
        assert_eq!(built.model.particles, [2, 1]);
        solve_everything(&ctx, "OH in H2O (ROKS)", &built, "spin-orbit", whole);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The ground state of the embedded radical's Hamiltonian belongs to the other irrep of the
/// molecule's mirror plane than its restricted open-shell determinant (the pi hole sits in the
/// other pi orbital, 3.7 mHa lower): the couplings of the determinant to that irrep vanish, so
/// VQE and ADAPT-VQE from zero parameters stay at the lowest energy of the determinant's own
/// irrep, whichever pool. The two pi orbitals are near-degenerate (`Embedding::swaps`), and the
/// run from the determinant with the hole in the other one reaches the exact energy of the
/// calculation's sector (its alpha and beta electron counts): the lowest eigenvalue of the whole
/// particle-number basis, 0.8 mHa lower, lies in the spin-flipped sector, which the embedded
/// Hamiltonian (alpha and beta potentials differ) does not share with it.
#[test]
fn embedding_open_shell_swapped_pi_hole_lowers_the_adapt_energy_toward_the_exact_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, false);
        let roks = integrals
            .restricted_open_shell("lda", particles, &tight())
            .unwrap();
        let embedding = integrals
            .embed_roks(&roks, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let state = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let active = ActiveOptions {
            frozen: 2,
            active_orbitals: Some(4),
            buffer: None,
        };
        let swaps = embedding.swaps(&integrals, &state, &active).unwrap();
        eprintln!("swaps of the boundary: {swaps:?}");
        assert!(!swaps.is_empty(), "the pi orbitals are near-degenerate");
        let primary = embedding.hamiltonian(&integrals, &state, &active).unwrap();
        let mut ends = Vec::new();
        for (name, swap) in std::iter::once(("determinant of the ROKS state", None))
            .chain(swaps.iter().map(|s| ("swapped", Some(s))))
        {
            let built = embedding
                .hamiltonian_with(&integrals, &state, &active, swap)
                .unwrap();
            let problem = built
                .model
                .problem_with(
                    &ctx,
                    &ProblemOptions {
                        pool: "spin-orbit-generalized".into(),
                        dense: true,
                        ..adapt_options()
                    },
                )
                .unwrap();
            let fci = exact(&problem);
            let any_sector = exact_any_sector(&problem);
            let adapt = problem.solve(&growth(true, 12), None).unwrap();
            eprintln!(
                "{name}: reference {:.8}, ADAPT-VQE {:.8} ({} operators), exact of the sector {fci:.8}, \
                 lowest of every sector {any_sector:.8}",
                built.report.reference_energy,
                adapt.energy,
                adapt.indices.len()
            );
            for (size, lowest, halves, holds) in blocks_of(&problem) {
                eprintln!(
                    "    block of {size}: lowest {lowest:.8}, halves {halves:?}, reference {holds}"
                );
            }
            let (sector, size) = reference_block_lowest(&problem);
            eprintln!(
                "{name}: sector of the reference holds {size} of {} determinants, lowest {sector:.8} \
                 (exact {fci:.8}, ADAPT {:.8})",
                problem.basis.as_ref().unwrap().len(),
                adapt.energy
            );
            ends.push((built.report.reference_energy, adapt.energy, fci));
        }
        // Every candidate is the same Hamiltonian and sector: one exact energy. ADAPT-VQE from
        // the determinant of the ROKS state ends at the lowest energy of its irrep, 2.8 mHa above;
        // from the determinant with the hole in the other pi orbital it reaches the exact energy
        // of the sector (the block of that irrep is 6 of the 56 determinants, and ADAPT's
        // energy is its lowest eigenvalue).
        for end in &ends {
            assert!((end.2 - ends[0].2).abs() < 1e-8, "{ends:?}");
        }
        assert!(ends[1].0 < ends[0].0 - 1e-3, "{ends:?}");
        assert!(ends[0].1 - ends[0].2 > 2e-3, "{ends:?}");
        assert!((ends[1].1 - ends[1].2).abs() < 1e-6, "{ends:?}");
        assert!((primary.report.reference_energy - ends[0].0).abs() < 1e-12);
    }
    assert_eq!(ctx.memory_used(), 0);
}
