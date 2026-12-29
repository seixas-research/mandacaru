//! The point characters of an active model prune its ADAPT pool (`ModelProblem::problem_with`). On
//! the resolved aligned water the pruned count is the one the orbital signatures give, every
//! pruned operator has a zero gradient at the reference, and one ADAPT step is the same on both
//! pools; orbitals without a signature prune nothing and the problem records which; a method that
//! keeps the whole pool records why, carries no characters, and leaves a molecule's characters off
//! the proposal graph.
use crate::paw_forces_support::synthetic::{integrals_with, solve, Method};
use crate::point_group_support::{
    adapt_options, aligned_water, bent_h3_problems, hydrogens, irreps_of, SPIN_PAIR,
};

use mandacaru_algebra::{CrystalPointSymmetry, PointGroupKind};
use mandacaru_math::Context;
use mandacaru_molecular::ScfOptions;
use mandacaru_quantum::{
    model::ProblemOptions,
    optimizer::{Method as Optimizer, Options},
    search::learning::graph::BipartiteGraph,
    symmetries::PoolPruning,
    ModelProblem, SolveOptions,
};

/// The spatial orbital indices (modulo the active count) of the spin orbitals an excitation
/// label names: `S(2->7)` and `D(1,2->7,8)` for six active orbitals give `[2, 1]` and `[1, 2, 1, 2]`.
fn label_orbitals(label: &str, active: usize) -> Vec<usize> {
    let inside = label.split_once('(').unwrap().1.trim_end_matches(')');
    inside
        .replace("->", ",")
        .split(',')
        .map(|n| n.trim().parse::<usize>().unwrap() % active)
        .collect()
}

#[test]
fn the_point_group_prunes_the_water_pool_to_the_operators_that_can_lower_the_energy() {
    // On the aligned water of the resolved 0.20 Angstrom grid (frozen oxygen 1s, six
    // active orbitals A1 B1 B2 A1 B1 A1, 4 + 4 electrons, the fermionic pool with singles).
    // (a) the pruned count, from the signatures of the orbitals and not from the characters the
    // pool filter used; (b) the exact gradient of every pruned operator at the reference is zero;
    // (c) one ADAPT step picks the same operator and reaches the same energy on both pools.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let state = base
            .mean_field(
                "rhf",
                [5, 5],
                &ScfOptions {
                    tolerance: 1e-12,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(state.converged);
        let model = state
            .active_model(
                &base,
                r#"{"frozen": [0], "orbitals": [1, 2, 3, 4, 5, 6], "symmetry": true}"#,
            )
            .unwrap();
        let irreps = model.orbital_irreps.as_ref().expect("symmetry is on");
        let names: Vec<&str> = model
            .orbital_indices
            .iter()
            .map(|&p| irreps.labels[p].as_str())
            .collect();
        assert_eq!(names, ["A1", "B1", "B2", "A1", "B1", "A1"]);
        assert!(model.crystal_point_symmetry.is_some());

        let whole = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let pruned = model.problem_with(&ctx, &adapt_options()).unwrap();
        let Some(PoolPruning::Pruned {
            built,
            dropped,
            generators,
        }) = pruned.pool_pruning.clone()
        else {
            panic!("the water is pruned: {:?}", pruned.pool_pruning)
        };

        // (a) The count. An operator survives when every generator of the subgroup leaves the
        // product of the signs of the orbitals it names at +1 (the signs are +-1, so created and
        // annihilated orbitals count alike).
        let conserves = |label: &str| {
            let orbitals = label_orbitals(label, model.m);
            (0..irreps.generators.len()).all(|j| {
                orbitals
                    .iter()
                    .map(|&p| {
                        irreps.orbital[model.orbital_indices[p]]
                            .as_ref()
                            .expect("every active orbital has a signature")
                            .0[j]
                    })
                    .product::<i8>()
                    == 1
            })
        };
        let expected: Vec<&str> = whole
            .pool
            .iter()
            .map(|g| g.label.as_str())
            .filter(|label| conserves(label))
            .collect();
        println!(
            "water pool: {built} built, {dropped} dropped, {} kept, generators {generators:?}",
            pruned.pool.len()
        );
        assert_eq!(built, whole.pool.len());
        assert_eq!(built - dropped, pruned.pool.len());
        assert!(dropped > 0 && !generators.is_empty());
        let kept: Vec<&str> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
        assert_eq!(
            kept, expected,
            "the pruned pool is what the signatures allow"
        );

        // (b) Every pruned operator, singles and doubles alike, has a zero gradient at the
        // reference determinant; the doubles are the ones that only symmetry makes vanish.
        let reference = whole.prepare_state(&[], &[], false).unwrap();
        let gradients = whole.pool_gradients(&reference, false).unwrap();
        let (mut worst_pruned, mut largest_kept, mut pruned_doubles) = (0f64, 0f64, 0usize);
        for (generator, gradient) in whole.pool.iter().zip(&gradients) {
            if kept.contains(&generator.label.as_str()) {
                largest_kept = largest_kept.max(gradient.abs());
            } else {
                worst_pruned = worst_pruned.max(gradient.abs());
                pruned_doubles += usize::from(generator.label.starts_with('D'));
            }
        }
        println!(
            "pruned doubles {pruned_doubles}; worst pruned gradient {worst_pruned:.3e}, largest \
             kept gradient {largest_kept:.3e}"
        );
        assert!(pruned_doubles > 0, "the pruned set holds doubles");
        assert!(
            worst_pruned < 1e-10,
            "a pruned operator has a gradient {worst_pruned:.3e}"
        );
        assert!(largest_kept > 1e-4, "the kept operators carry the gradient");

        // (c) One ADAPT step.
        let step = SolveOptions {
            adapt: true,
            max_growth: 1,
            gradient_tolerance: Some(1e-10),
            optimizer: Options {
                method: Optimizer::Bfgs,
                tolerance: Some(1e-13),
                max_iterations: 500,
                max_evaluations: 20000,
                ..Default::default()
            },
            ..Default::default()
        };
        let on_whole = whole.solve(&step, None).unwrap();
        let on_pruned = pruned.solve(&step, None).unwrap();
        println!(
            "one ADAPT step: {:?} {:+.12} against {:?} {:+.12}",
            on_whole.labels, on_whole.energy, on_pruned.labels, on_pruned.energy
        );
        assert_eq!(on_whole.labels.len(), 1);
        assert_eq!(on_whole.labels, on_pruned.labels);
        assert!((on_whole.energy - on_pruned.energy).abs() < 1e-10);

        // The taper and the symmetry sector run after the pruning: the pool they get is the
        // pruned one (30), and nothing is left for them to drop from it.
        let tapered = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    taper: true,
                    ..adapt_options()
                },
            )
            .unwrap();
        let sectored = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    symmetry_sector: true,
                    ..adapt_options()
                },
            )
            .unwrap();
        println!(
            "tapered: {} qubits, pool {}, dropped by the taper {}; symmetry sector: {} of {} \
             determinants, pool {}, dropped {}",
            tapered.n_qubits(),
            tapered.pool.len(),
            tapered.dropped.len(),
            sectored.basis.as_ref().unwrap().len(),
            sectored.number_dimension().unwrap(),
            sectored.pool.len(),
            sectored.dropped.len(),
        );
        assert!(tapered.taper.is_some() && tapered.dropped.is_empty());
        assert_eq!(tapered.pool.len(), pruned.pool.len());
        assert!(sectored.dropped.is_empty());
        assert_eq!(sectored.pool.len(), pruned.pool.len());
        assert!(sectored.pool_pruning.is_some() && tapered.pool_pruning.is_some());

        // The reduced model keeps the characters of the orbitals it keeps (one entry per orbital
        // of the reduced model, each row still conserved) and prunes its pool the same way.
        let reduced = model.reduce(&ctx, &[0], &[1, 2, 3, 4, 5]).unwrap();
        let characters = reduced.crystal_point_symmetry.as_ref().unwrap();
        let full = model.crystal_point_symmetry.as_ref().unwrap();
        assert_eq!(characters.n_orbitals(), 5);
        for (row, long) in characters.characters.iter().zip(&full.characters) {
            assert_eq!(row.as_slice(), &long[1..]);
            assert!(reduced.conserves_point_characters(row));
        }
        let smaller = reduced.problem_with(&ctx, &adapt_options()).unwrap();
        assert!(matches!(
            smaller.pool_pruning,
            Some(PoolPruning::Pruned { dropped, .. }) if dropped > 0
        ));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn orbitals_without_a_signature_leave_the_pool_whole_and_the_record_names_them() {
    // Partial labels never prune. The bent H3 of the irreps test with its two empty
    // orbitals (an a1 and the b1) mixed by 0.5 rad: neither is an eigenvector of a generator, so the active space has two
    // orbitals without a signature (the coarse 0.35 Angstrom water has such orbitals too, but its
    // closed-shell state puts an occupied and a virtual orbital in one multiplet, which the
    // symmetry selection refuses before it gets here).
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        let base = integrals_with(&ctx, &points, "lda", 0, None);
        let mut state = solve(&base, Method::Hf("rhf"), SPIN_PAIR);
        let (_, irreps) = irreps_of(&base, &state);
        // The virtual a1 (the last of the two) and the virtual b1: two empty orbitals, so the
        // selection (which refuses an occupied and an empty orbital in one multiplet) goes on.
        let a1 = irreps.labels.iter().rposition(|l| l == "A1").unwrap();
        let b1 = irreps.labels.iter().position(|l| l == "B1").unwrap();
        assert!(
            a1 >= 1 && b1 >= 1,
            "orbital 0 is the occupied one: {:?}",
            irreps.labels
        );
        let (s, c) = 0.5f64.sin_cos();
        for r in 0..3 {
            let (x, y) = (state.model_orbitals[(r, a1)], state.model_orbitals[(r, b1)]);
            state.model_orbitals[(r, a1)] = x * c + y * s;
            state.model_orbitals[(r, b1)] = y * c - x * s;
        }
        let model = state
            .active_model(&base, r#"{"orbitals": 3, "symmetry": true}"#)
            .unwrap();
        let irreps = model.orbital_irreps.as_ref().expect("symmetry is on");
        assert_eq!(model.orbital_indices, [0, 1, 2]);
        assert!(irreps.orbital[a1].is_none() && irreps.orbital[b1].is_none());
        assert!(model.crystal_point_symmetry.is_none());

        let plain = state.active_model(&base, r#"{"orbitals": 3}"#).unwrap();
        let problem = model.problem_with(&ctx, &adapt_options()).unwrap();
        let whole = plain.problem_with(&ctx, &adapt_options()).unwrap();
        assert_eq!(problem.pool.len(), whole.pool.len());
        let Some(PoolPruning::Skipped(reason)) = &problem.pool_pruning else {
            panic!("the pool is left whole by name: {:?}", problem.pool_pruning)
        };
        let (low, high) = (a1.min(b1), a1.max(b1));
        assert!(
            reason.contains(&format!(
                "source orbital(s) {low}, {high} have no irrep signature"
            )),
            "{reason}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn excited_state_runs_keep_the_whole_pool_and_a_molecules_characters_stay_off_the_graph() {
    // Two follow-ups of the pruning. (1) A run that looks for excited states keeps the whole pool, the record
    // says why, and no point characters are left on the problem (the symmetry sector would read
    // them). (2) The proposal graph annotates only a crystal's characters: the trained models
    // were built with the columns at zero for a molecule.
    let (a, b, c) = (1.3, 0.8, 1.0);
    let (ctx, points) = hydrogens(&[[a, 0., -b], [-a, 0., -b], [0., 0., c]]);
    {
        let (ground, excited, whole) = bent_h3_problems(
            &ctx,
            &points,
            "the method can look for excited states, so every irrep must be reachable",
        );
        assert!(matches!(
            ground.pool_pruning,
            Some(PoolPruning::Pruned { dropped, .. }) if dropped > 0
        ));
        assert!(ground.pool.len() < whole.pool.len());
        assert_eq!(excited.pool.len(), whole.pool.len());
        let Some(PoolPruning::Skipped(reason)) = &excited.pool_pruning else {
            panic!("the whole pool is recorded: {:?}", excited.pool_pruning)
        };
        assert!(reason.contains("look for excited states"), "{reason}");
        assert!(excited.point_symmetry.is_none());
        // A learned-proposal method (`vasqa`, `valsqa`) keeps the whole pool the same way, with its
        // own reason: the engine's table says which methods (`methods.rs` unit test).
        let (_, learned, _) = bent_h3_problems(
            &ctx,
            &points,
            "learned-proposal method: its trained model reads the whole pool",
        );
        assert_eq!(learned.pool.len(), whole.pool.len());
        assert!(matches!(
            &learned.pool_pruning,
            Some(PoolPruning::Skipped(reason))
                if reason == "learned-proposal method: its trained model reads the whole pool"
        ));
        assert!(learned.point_symmetry.is_none());

        // (2) The molecular problem carries its characters, tagged as a molecule's, and its
        // graph annotates the four columns with them, exactly as it does a crystal's.
        let molecular = ground.point_symmetry.as_ref().expect("the pruned problem");
        assert_eq!(molecular.kind, PointGroupKind::Molecule);
        let graph = BipartiteGraph::from_problem(&ground).unwrap();
        assert_eq!(graph.qubit.ncols(), 8);
        assert!(graph.qubit.column(7).iter().all(|&x| x == 1.));
        assert!(graph.qubit.columns(4, 3).iter().any(|&x| x != 0.));
        let orbitals = molecular.n_orbitals();
        for i in 0..graph.qubit.nrows() {
            for axis in 0..molecular.characters.len().min(3) {
                assert_eq!(
                    graph.qubit[(i, 4 + axis)],
                    molecular.characters[axis][i % orbitals].re
                );
            }
        }
        // A problem without characters (the excited one) leaves the columns at zero.
        let bare = BipartiteGraph::from_problem(&excited).unwrap();
        assert!(bare.qubit.columns(4, 4).iter().all(|&x| x == 0.));
        let crystal =
            CrystalPointSymmetry::new(molecular.labels.clone(), molecular.characters.clone())
                .unwrap();
        assert_eq!(crystal.kind, PointGroupKind::Crystal);
        let annotated =
            BipartiteGraph::from_problem(&excited.with_point_symmetry(&crystal).unwrap()).unwrap();
        assert_eq!(annotated.qubit.columns(4, 4), graph.qubit.columns(4, 4));
    }
    assert_eq!(ctx.memory_used(), 0);
}
