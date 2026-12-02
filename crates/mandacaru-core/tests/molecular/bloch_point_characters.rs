//! The point characters of the spin-free k-space Bloch model on a mesh of three points, where the
//! two `p` functions across the chain make a degenerate pair at Gamma and at each `k != 0`. Each
//! cluster is rotated into eigenvectors of the operations that keep its momenta; this file
//! measures that every operation is diagonal to round-off in the clusters of every momentum or in
//! none (so the characters attached to orbitals of different momenta are comparable), that the
//! mirrors across the chain are among the first, that the characters tell the two columns of a
//! pair apart and prune the pool beyond the momentum, and that the pruned pool drops no generator
//! that can lower the energy.
//!
//! The system is a hydrogen chain along `a1` with a square cross-section (the point group of the
//! lattice is `D4h`, whose quarter turn and mirrors do not commute) in the `DZP` basis. Needs
//! `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support::{aligned_hydrogen_chain, cells_with_basis};
use crate::point_group_support::adapt_options;

use mandacaru_math::Context;
use mandacaru_molecular::{
    double_factorized::Representation,
    periodic::symmetry::{periodic_representations, supercell_detection},
    MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::{
    model::ProblemOptions,
    optimizer::{Method as Optimizer, Options},
    symmetries::PoolPruning,
    ModelProblem, SolveOptions,
};
use nalgebra::DMatrix;
use std::collections::BTreeSet;
use std::sync::Arc;

/// The mesh: three points along the chain.
const POINTS: usize = 3;

/// The window of the pool test: the two occupied orbitals of `k != 0`, and the pairs of `p`
/// functions across the chain at Gamma (11, 12) and at `k = 1, 2` (13 to 16), the lowest
/// orbital frozen. Sixteen qubits, four active electrons.
const WINDOW: &str =
    r#"{"symmetry": true, "frozen": [0], "orbitals": [1, 2, 11, 12, 13, 14, 15, 16]}"#;

fn scf() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

fn adapt_steps(growth: usize) -> SolveOptions {
    SolveOptions {
        adapt: true,
        max_growth: growth,
        gradient_tolerance: Some(1e-10),
        optimizer: Options {
            method: Optimizer::Bfgs,
            tolerance: Some(1e-13),
            max_iterations: 500,
            max_evaluations: 20000,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn the_point_characters_of_the_k_space_chain_come_from_the_same_operations_at_every_momentum() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let setup = cells_with_basis(
            &ctx,
            "lda-sr",
            false,
            &aligned_hydrogen_chain(),
            1,
            [0.; 3],
            "DZP",
        );
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [POINTS, 1, 1], None).unwrap();
        let electrons = integrals.neutral_electrons();
        let rhf = integrals
            .mean_field("rhf", [electrons / 2, electrons - electrons / 2], &scf())
            .unwrap();
        assert!(rhf.converged);
        let (model, momentum) = rhf
            .bloch_model(&integrals, Some(WINDOW), Representation::Dense)
            .unwrap();
        let n = model.orbital_indices.len();
        assert_eq!(model.orbital_indices, [1, 2, 11, 12, 13, 14, 15, 16]);
        let energies: Vec<f64> = model
            .orbital_indices
            .iter()
            .map(|&column| rhf.energies[0][column])
            .collect();
        let at_gamma = |p: usize| momentum.orbital_k[p] == [0, 0, 0];
        println!(
            "scalar chain, {POINTS} cells, DZP: {n} active orbitals, momentum of each {:?}, level \
             of each {:?}",
            momentum.orbital_k.iter().map(|k| k[0]).collect::<Vec<_>>(),
            energies
                .iter()
                .map(|e| (e * 1e6).round() / 1e6)
                .collect::<Vec<_>>()
        );
        // Every pair of equal level and momentum holds two columns: a cluster the rotation acts
        // on, at Gamma and at the other momenta.
        let pairs = |gamma: bool| {
            (0..n)
                .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
                .filter(|&(p, q)| {
                    momentum.orbital_k[p] == momentum.orbital_k[q]
                        && (energies[p] - energies[q]).abs() <= 1e-8
                        && at_gamma(p) == gamma
                })
                .count()
        };
        println!(
            "clusters of two columns at one momentum: {} at Gamma, {} at k != 0",
            pairs(true),
            pairs(false)
        );
        assert!(pairs(true) >= 1 && pairs(false) >= 2);

        // The operations of the detection on the active orbitals: for each one that keeps every
        // momentum, how far it is from diagonal inside the clusters of Gamma and of the other
        // momenta. An operation the clusters diagonalized is small at both; the others are not.
        let detection = supercell_detection(&integrals).unwrap();
        let all = model.bloch_orbitals.as_ref().unwrap();
        let orbitals = all.select_columns(&model.orbital_indices);
        let reps = periodic_representations(&integrals, &detection, &orbitals).unwrap();
        let (mut keeps, mut flips) = (0usize, 0usize);
        let (mut diagonal_everywhere, mut diagonal_somewhere, mut diagonal_nowhere) =
            (Vec::new(), Vec::new(), Vec::new());
        for (index, (label, u)) in reps.labels.iter().zip(&reps.matrices).enumerate() {
            let (mut crosses, mut gamma, mut other) = (0f64, 0f64, 0f64);
            for p in 0..n {
                for q in 0..n {
                    let element = u[(p, q)].norm();
                    if momentum.orbital_k[p] != momentum.orbital_k[q] {
                        crosses = crosses.max(element);
                    } else if p != q && (energies[p] - energies[q]).abs() <= 1e-8 {
                        if at_gamma(p) {
                            gamma = gamma.max(element);
                        } else {
                            other = other.max(element);
                        }
                    }
                }
            }
            if crosses > 1e-6 {
                flips += 1;
                continue;
            }
            keeps += 1;
            println!(
                "operation {index} {label}: largest element between two columns of a cluster, at \
                 Gamma {gamma:.1e}, at k != 0 {other:.1e}"
            );
            // An operation is either diagonal to round-off in every cluster or far from it: a
            // residual in between is a basis the rotation left to chance.
            assert!(
                [gamma, other].iter().all(|e| !(1e-10..=0.1).contains(e)),
                "operation {index} {label} is neither diagonal nor far from it: {gamma:e}, {other:e}"
            );
            let (small_at_gamma, small_elsewhere) = (gamma < 1e-10, other < 1e-10);
            match (small_at_gamma, small_elsewhere) {
                (true, true) => diagonal_everywhere.push(index),
                (false, false) => diagonal_nowhere.push(index),
                _ => diagonal_somewhere.push(index),
            }
        }
        println!(
            "operations: {keeps} keep every momentum, {flips} send k to -k; diagonal in the \
             clusters of both Gamma and k != 0: {}, of neither: {}, of one only: {}",
            diagonal_everywhere.len(),
            diagonal_nowhere.len(),
            diagonal_somewhere.len()
        );
        assert!(flips > 0 && keeps > 0);
        // The characters must be comparable across momenta: no operation is diagonal where one
        // momentum's clusters are and not where another's are.
        assert!(
            diagonal_somewhere.is_empty(),
            "operations diagonal at one momentum only: {diagonal_somewhere:?}"
        );
        // The mirrors across the chain are diagonal at both; the quarter turn and the diagonal
        // mirrors, which do not commute with them, are diagonal at neither.
        assert!(!diagonal_everywhere.is_empty() && !diagonal_nowhere.is_empty());

        // The characters the model keeps: the rows that tell the two columns of a pair apart (a
        // mirror across the chain: `+1` on one, `-1` on the other) are the ones that depend on the
        // rotation of the cluster. The half turn about the chain and the translations are the
        // same number on both columns, in any basis.
        let characters = model
            .crystal_point_symmetry
            .as_ref()
            .expect("the Bloch orbitals carry characters");
        let splitting = characters
            .characters
            .iter()
            .filter(|row| {
                (0..n).any(|p| {
                    (p + 1..n).any(|q| {
                        momentum.orbital_k[p] == momentum.orbital_k[q]
                            && (energies[p] - energies[q]).abs() <= 1e-8
                            && (row[p] - row[q]).norm() > 0.1
                    })
                })
            })
            .count();
        println!(
            "characters kept on the model: {:?}, {splitting} of them tell the two columns of a \
             pair apart",
            characters.labels
        );
        assert!(splitting >= 1);

        // The pools: the whole one, the one the momentum prunes, and the one the momentum and the
        // characters prune.
        let whole = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let options = ProblemOptions {
            bloch_momentum: Some(momentum.clone()),
            ..adapt_options()
        };
        let by_momentum = whole.with_momentum(&momentum).unwrap();
        let pruned = model.problem_with(&ctx, &options).unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned.pool_pruning.clone() else {
            panic!("the Bloch orbitals are labeled: {:?}", pruned.pool_pruning)
        };
        println!(
            "pool: {} generators, {} kept by the momentum, {} by the momentum and the characters \
             ({built} built, {dropped} dropped by the characters)",
            whole.pool.len(),
            by_momentum.pool.len(),
            pruned.pool.len()
        );
        assert_eq!(built, by_momentum.pool.len());
        assert_eq!(built - dropped, pruned.pool.len());
        // The characters drop generators the momentum alone keeps: the pruning is not the
        // momentum's alone.
        assert!(pruned.pool.len() < by_momentum.pool.len());
        assert!(by_momentum.pool.len() < whole.pool.len());
        let kept: BTreeSet<&str> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
        let kept_by_momentum: BTreeSet<&str> =
            by_momentum.pool.iter().map(|g| g.label.as_str()).collect();
        assert!(kept.is_subset(&kept_by_momentum));

        // The gradient of every dropped generator, on the reference and on the state of one
        // growth step.
        let reference = whole.prepare_state(&[], &[], false).unwrap();
        let on_reference = whole.pool_gradients(&reference, false).unwrap();
        let grown = whole.solve(&adapt_steps(1), None).unwrap().state;
        let on_grown = whole.pool_gradients(&grown, true).unwrap();
        let worst = |gradients: &[f64], keep: &BTreeSet<&str>| {
            let (mut worst, mut live, mut lost) = (0f64, 0usize, 0usize);
            for (generator, gradient) in whole.pool.iter().zip(gradients) {
                live += usize::from(gradient.abs() > 1e-8);
                if !keep.contains(generator.label.as_str()) {
                    worst = worst.max(gradient.abs());
                    lost += usize::from(gradient.abs() > 1e-8);
                }
            }
            (worst, live, lost)
        };
        let (reference_momentum, _, _) = worst(&on_reference, &kept_by_momentum);
        let (reference_characters, _, _) = worst(&on_reference, &kept);
        let (grown_momentum, live, lost_momentum) = worst(&on_grown, &kept_by_momentum);
        let (grown_characters, _, lost_characters) = worst(&on_grown, &kept);
        println!(
            "largest gradient of a dropped generator: reference {reference_momentum:.2e} \
             (momentum), {reference_characters:.2e} (momentum and characters); one growth step \
             {grown_momentum:.2e}, {grown_characters:.2e}; {live} of {} generators live after one \
             step, {lost_momentum} lost by the momentum, {lost_characters} by the momentum and the \
             characters",
            whole.pool.len()
        );
        assert!(reference_characters < 1e-8 && grown_characters < 1e-8);

        let on_whole = whole.solve(&adapt_steps(6), None).unwrap().energy;
        let on_momentum = by_momentum.solve(&adapt_steps(6), None).unwrap().energy;
        let on_pruned = pruned.solve(&adapt_steps(6), None).unwrap().energy;
        let basis = whole.register("the exact reference").unwrap();
        let dense = whole.hamiltonian.dense(&ctx, basis).unwrap();
        let d = basis.len();
        let matrix = DMatrix::from_fn(d, d, |r, c| dense.as_slice()[r * d + c]);
        let exact = matrix
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        println!(
            "six ADAPT steps: whole pool {on_whole:.10} Ha, momentum-pruned {on_momentum:.10} Ha, \
             momentum and characters {on_pruned:.10} Ha; exact ground energy of the sector \
             {exact:.10} Ha; total {:.1} s",
            started.elapsed().as_secs_f64()
        );
        assert!(on_whole > exact - 1e-9);
        assert!((on_pruned - on_whole).abs() < 1e-8 && (on_momentum - on_whole).abs() < 1e-8);
    }
    assert_eq!(ctx.memory_used(), 0);
}
