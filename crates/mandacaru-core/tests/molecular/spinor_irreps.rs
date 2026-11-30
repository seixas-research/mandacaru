//! The double group on spinor (spin-orbit) models: the double-group labels of the spinors prune
//! the ADAPT pool as the point group does a spin-free model's.
//!
//! * the lifts to spinors: a half turn squares to the `2 pi` element `-1`, a mirror lifts like the
//!   half turn about its normal, the inversion lifts to the identity, and the Abelian double
//!   group they make has orthogonal one-dimensional spinor characters (`double_group.rs`);
//! * HBr on the fully relativistic PBE set, on a grid axis, with symmetry on: every active spinor
//!   has a character `+-i` of the lifted half turn about the bond (a Kramers pair carries opposite
//!   ones), the pool is pruned to what the characters allow, every pruned operator has a zero
//!   gradient at the reference, one ADAPT step is the same on both pools, the exact ground energy
//!   is that of the unrotated model, a method that keeps the whole pool records why, and spinors
//!   that are no eigenvectors leave the pool whole with the reason;
//! * the spinor Bloch model of an HCl supercell at Gamma, likewise, and its refusals: a method that
//!   keeps the whole pool, the analytic force and a density in the reference's orbitals, a mesh
//!   above `1 x 1 x 1` and a double-factorized tensor (the last two without a calculation).
//!
//! The HBr and HCl tests need `MANDACARU_PAW_PATH`.
use crate::paw_molecular_support::{analytic_shells, molecule_with};
use crate::paw_supercell_support::{cells_of, Primitive};
use crate::point_group_support::adapt_options;

use mandacaru_algebra::PointGroupKind;
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    double_factorized::Representation, paw::Arrays, MolecularIntegrals, ScfOptions,
};
use mandacaru_periodic::{
    description::Operations,
    space_group::double_group::{su2, DoubleGroup},
};
use mandacaru_quantum::{
    model::ProblemOptions,
    optimizer::{Method as Optimizer, Options},
    symmetries::PoolPruning,
    ModelProblem, QuantumProblem, SolveOptions,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::sync::Arc;

fn multiply(a: &[[C64; 2]; 2], b: &[[C64; 2]; 2]) -> [[C64; 2]; 2] {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c]))
}

fn gap(a: &[[C64; 2]; 2], b: &[[C64; 2]; 2]) -> f64 {
    (0..4)
        .map(|k| (a[k / 2][k % 2] - b[k / 2][k % 2]).norm())
        .fold(0., f64::max)
}

#[test]
fn a_lifted_half_turn_squares_to_the_two_pi_element_and_the_double_group_is_abelian() {
    let half_turn = Matrix3::from_diagonal(&Vector3::new(-1., -1., 1.));
    let mirror = Matrix3::from_diagonal(&Vector3::new(1., 1., -1.));
    let inversion = -Matrix3::identity();
    let (c2, sigma, i) = (su2(&half_turn), su2(&mirror), su2(&inversion));
    let one = su2(&Matrix3::identity());
    let minus_one: [[C64; 2]; 2] = std::array::from_fn(|r| {
        std::array::from_fn(|c| if r == c { -one[r][c] } else { one[r][c] })
    });
    // A half turn and a mirror square to the turn by 2 pi, the inversion to the identity, and a
    // mirror acts on the spin as the half turn about its normal (`sigma = i C2`).
    assert!(gap(&multiply(&c2, &c2), &minus_one) < 1e-12);
    assert!(gap(&multiply(&sigma, &sigma), &minus_one) < 1e-12);
    assert!(gap(&i, &one) < 1e-12);
    assert!(gap(&c2, &sigma) < 1e-12);

    // The double group of C2h in its own axes (E, C2, i, sigma_h): eight elements, four
    // one-dimensional spinor irreps whose character on the `2 pi` element is `-1`.
    let elements = [Matrix3::identity(), half_turn, inversion, mirror];
    let operations = Operations {
        rotations: elements
            .iter()
            .map(|r| std::array::from_fn(|k| r[(k / 3, k % 3)] as i32))
            .collect(),
        translations: vec![[0.; 3]; 4],
        atom_maps: vec![Vec::new(); 4],
        anti_unitary: None,
    };
    let group = DoubleGroup::from_description(&operations, &Matrix3::identity(), None).unwrap();
    assert_eq!(group.unitary.len(), 8);
    let spinor: Vec<_> = group.irreps.iter().filter(|irrep| irrep.spinor).collect();
    assert_eq!(spinor.len(), 4);
    assert!(group.irreps.iter().all(|irrep| irrep.dimension == 1));
    for irrep in &spinor {
        assert!((irrep.characters[group.bar_e] + C64::new(1., 0.)).norm() < 1e-9);
    }
    assert_eq!(group.product[group.bar_e][group.bar_e], 0);
    for a in &group.irreps {
        for b in &group.irreps {
            let overlap: C64 = a
                .characters
                .iter()
                .zip(&b.characters)
                .map(|(x, y)| x * y.conj())
                .sum();
            let expected = if a.index == b.index { 8. } else { 0. };
            assert!(
                (overlap - C64::new(expected, 0.)).norm() < 1e-9,
                "{overlap}"
            );
        }
    }
    // The lifted half turn has the characters `+-i` (one of each sign among the spinor irreps),
    // the inversion `+-1`.
    let character_of =
        |op: usize, irrep: &mandacaru_periodic::space_group::double_group::DoubleIrrep| {
            let element = group
                .unitary
                .iter()
                .position(|e| e.op_index == op && e.spin_sign == 1)
                .unwrap();
            irrep.characters[element]
        };
    let turns: Vec<C64> = spinor.iter().map(|irrep| character_of(1, irrep)).collect();
    assert!(turns
        .iter()
        .all(|x| (x * x + C64::new(1., 0.)).norm() < 1e-9));
    assert!(turns.iter().sum::<C64>().norm() < 1e-9);
    let parities: Vec<C64> = spinor.iter().map(|irrep| character_of(2, irrep)).collect();
    assert!(parities
        .iter()
        .all(|x| (x * x - C64::new(1., 0.)).norm() < 1e-9));
}

fn scf() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

/// HBr on `pbe-fr` with the spin-orbit term, analytic s and p shells, in a 12 Bohr box, the bond
/// along the grid's z axis through its center (the grid is centered on the atoms, so the half turn
/// and the mirrors about the bond map the grid onto itself).
fn aligned_hbr(ctx: &Context) -> MolecularIntegrals {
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
        &[[6., 6., 3.5], [6., 6., 6.25]],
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

/// The spin-orbit pool in the particle-number sector, as the engine builds it for a spinor model.
fn spinor_options() -> ProblemOptions {
    ProblemOptions {
        pool: "spin-orbit".into(),
        ..adapt_options()
    }
}

/// The spinor modes (indices into the active spinors) an excitation label names: `S(1->4)` and
/// `D(0,1->4,5)` give `[1, 4]` and `[0, 1, 4, 5]`.
fn label_modes(label: &str) -> Vec<usize> {
    let inside = label.split_once('(').unwrap().1.trim_end_matches(')');
    inside
        .replace("->", ",")
        .split(',')
        .map(|n| n.trim().parse::<usize>().unwrap())
        .collect()
}

fn lowest_level(problem: &QuantumProblem) -> f64 {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

fn one_adapt_step() -> SolveOptions {
    SolveOptions {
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
    }
}

/// The zero gradients of the operators a pool drops, and the largest of the ones it keeps.
fn gradients_at_reference(whole: &QuantumProblem, kept: &[&str]) -> (f64, f64, usize) {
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
    (worst_pruned, largest_kept, pruned_doubles)
}

#[test]
fn the_double_group_prunes_the_pool_of_a_spin_orbit_molecule_and_unlabeled_spinors_prune_nothing() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = aligned_hbr(&ctx);
        let mut state = base.mean_field("ghf", [4, 4], &scf()).unwrap();
        assert!(state.converged);
        // The two lowest occupied Kramers pairs frozen, the two pi pairs and the first empty one
        // active: six spinors, four electrons.
        let plain_spec = r#"{"orbitals": {"occupied": 2, "virtual": 1}}"#;
        let spec = r#"{"orbitals": {"occupied": 2, "virtual": 1}, "symmetry": true}"#;
        let model = state.active_model(&base, spec).unwrap();
        let plain = state.active_model(&base, plain_spec).unwrap();
        assert!(plain.orbital_irreps.is_none() && plain.crystal_point_symmetry.is_none());
        let irreps = model.orbital_irreps.as_ref().expect("symmetry is on");
        assert!(irreps.reason.is_none(), "{:?}", irreps.reason);
        assert!(irreps.frame.is_some());
        assert_eq!(irreps.generators, ["C2"]);
        assert_eq!(irreps.subgroup, "C2 double group");
        assert_eq!(model.orbital_indices.len(), 6);
        let signs: Vec<i8> = model
            .orbital_indices
            .iter()
            .map(|&p| {
                irreps.orbital[p]
                    .as_ref()
                    .expect("every active spinor is labeled")
                    .0[0]
            })
            .collect();
        println!(
            "HBr spinors: {} ({})",
            irreps.summary(&model.orbital_indices),
            irreps.group
        );

        // (a) The characters: `+-i` of the lifted half turn, a Kramers pair (time reversal
        // conjugates the character) carrying one of each, a closed shell totally symmetric.
        let characters = model
            .crystal_point_symmetry
            .as_ref()
            .expect("the spinors carry characters");
        assert_eq!(characters.kind, PointGroupKind::Molecule);
        let row = &characters.characters[0];
        assert!(row
            .iter()
            .zip(&signs)
            .all(|(c, &s)| (c - C64::new(0., f64::from(s))).norm() < 1e-12));
        assert!(row.iter().sum::<C64>().norm() < 1e-12, "{signs:?}");
        assert!(model.conserves_point_characters(row));

        // The labeled model's frame is turned: the analytic force and a density in the
        // reference's orbitals refuse it by name; the unlabeled one is the reference's own.
        let refused = model
            .require_reference_spinors("the analytic variational force of a spinor model")
            .unwrap_err();
        assert!(refused.to_string().contains("is refused"), "{refused}");
        assert!(plain.require_reference_spinors("a density").is_ok());

        // The frame is a turn inside each degenerate cluster: the exact ground energy is the
        // unrotated model's.
        let level = |m: &mandacaru_molecular::transform::Model| {
            lowest_level(&m.problem(&ctx, "jordan_wigner", true, true, true).unwrap())
        };
        let (rotated, unrotated) = (level(&model), level(&plain));
        println!(
            "HBr exact ground level: rotated {rotated:.12} Ha, reference frame {unrotated:.12} Ha"
        );
        assert!((rotated - unrotated).abs() < 1e-9);

        // (b) The pruned pool is what the signs allow: a label survives when the product of the
        // signs of the spinors it names is +1 (created and annihilated alike: `i^k (-i)^k`).
        let whole = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        assert!(whole.pool_pruning.is_none() && whole.point_symmetry.is_none());
        let pruned = model.problem_with(&ctx, &spinor_options()).unwrap();
        let Some(PoolPruning::Pruned {
            built,
            dropped,
            generators,
        }) = pruned.pool_pruning.clone()
        else {
            panic!("the spinors are labeled: {:?}", pruned.pool_pruning)
        };
        let conserves = |label: &str| {
            label_modes(label)
                .iter()
                .map(|&p| i32::from(signs[p]))
                .product::<i32>()
                == 1
        };
        let expected: Vec<&str> = whole
            .pool
            .iter()
            .map(|g| g.label.as_str())
            .filter(|label| conserves(label))
            .collect();
        println!(
            "HBr spinor pool: {built} built, {dropped} dropped, {} kept, generators {generators:?}",
            pruned.pool.len()
        );
        assert_eq!(built, whole.pool.len());
        assert_eq!(built - dropped, pruned.pool.len());
        assert!(dropped > 0 && generators == ["C2"]);
        let kept: Vec<&str> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
        assert_eq!(kept, expected);

        // Every pruned operator has a zero gradient at the reference.
        let (worst, largest, doubles) = gradients_at_reference(&whole, &kept);
        println!("pruned doubles {doubles}; worst pruned gradient {worst:.3e}, largest kept {largest:.3e}");
        assert!(
            worst < 1e-10,
            "a pruned operator has a gradient {worst:.3e}"
        );
        assert!(largest > 1e-8, "the kept operators carry the gradient");

        // One ADAPT step: the same operator and the same energy on both pools.
        let on_whole = whole.solve(&one_adapt_step(), None).unwrap();
        let on_pruned = pruned.solve(&one_adapt_step(), None).unwrap();
        println!(
            "one ADAPT step: {:?} {:+.12} against {:?} {:+.12}",
            on_whole.labels, on_whole.energy, on_pruned.labels, on_pruned.energy
        );
        assert_eq!(on_whole.labels.len(), 1);
        assert_eq!(on_whole.labels, on_pruned.labels);
        assert!((on_whole.energy - on_pruned.energy).abs() < 1e-10);

        // The pool `adapt-vqe` takes by default on a spinor model is the generalized one: counted
        // against its own whole pool, with the same zero gradients.
        let mut whole_general = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        whole_general
            .use_pool("spin-orbit-generalized", true)
            .unwrap();
        let pruned_general = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    pool: "spin-orbit-generalized".into(),
                    ..spinor_options()
                },
            )
            .unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned_general.pool_pruning.clone()
        else {
            panic!("pruned: {:?}", pruned_general.pool_pruning)
        };
        println!(
            "generalized pool: {built} built, {dropped} dropped, {} kept",
            pruned_general.pool.len()
        );
        assert_eq!(built, whole_general.pool.len());
        assert_eq!(built - dropped, pruned_general.pool.len());
        assert!(dropped > 0);
        let kept_general: Vec<&str> = pruned_general
            .pool
            .iter()
            .map(|g| g.label.as_str())
            .collect();
        let (worst, _, _) = gradients_at_reference(&whole_general, &kept_general);
        assert!(worst < 1e-10, "generalized pool: gradient {worst:.3e}");

        // A method that keeps the whole pool says why and leaves no characters on the problem.
        let excited = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    whole_pool: Some("the method can look for excited states".into()),
                    ..spinor_options()
                },
            )
            .unwrap();
        assert_eq!(excited.pool.len(), whole.pool.len());
        assert!(excited.point_symmetry.is_none());
        assert!(matches!(
            &excited.pool_pruning,
            Some(PoolPruning::Skipped(reason)) if reason.contains("excited states")
        ));

        // (d) All or nothing: turn the first spinor of one active pair into a mixture with the
        // first spinor of the empty one (two clusters of different energy). Neither is an
        // eigenvector of the half turn, no cluster rotation can make it one, and nothing is pruned.
        let m = base.m();
        let (a, b) = (2, 4);
        let (sin, cos) = 0.5f64.sin_cos();
        for r in 0..2 * m {
            let (x, y) = (state.model_orbitals[(r, a)], state.model_orbitals[(r, b)]);
            state.model_orbitals[(r, a)] = x * cos + y * sin;
            state.model_orbitals[(r, b)] = y * cos - x * sin;
        }
        let broken = state.active_model(&base, spec).unwrap();
        let labels = broken.orbital_irreps.as_ref().unwrap();
        assert!(labels.orbital[a].is_none() && labels.orbital[b].is_none());
        assert!(broken.crystal_point_symmetry.is_none());
        let problem = broken.problem_with(&ctx, &spinor_options()).unwrap();
        assert_eq!(problem.pool.len(), whole.pool.len());
        let Some(PoolPruning::Skipped(reason)) = &problem.pool_pruning else {
            panic!("the pool is left whole by name: {:?}", problem.pool_pruning)
        };
        println!("unlabeled spinors: {reason}");
        assert!(reason.contains("have no irrep signature"), "{reason}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// HCl on the fully relativistic LDA set in an orthorhombic cell, the bond along `c` through
/// the center of the `a`-`b` face (the half turn about the bond and its two mirrors map the grid
/// onto itself).
fn aligned_chain() -> Primitive {
    Primitive {
        lattice: Matrix3::from_diagonal(&Vector3::new(7., 7., 7.5)),
        shape: [20, 20, 22],
        atoms: vec![
            ("Cl", [0.5, 0.5, 0.15]),
            ("H", [0.5, 0.5, 0.15 + 2.41 / 7.5]),
        ],
    }
}

#[test]
fn the_double_group_prunes_the_pool_of_a_spinor_crystal_at_gamma() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let setup = cells_of(&ctx, "lda-fr", true, &aligned_chain(), 1, [0.; 3]);
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [1, 1, 1], None).unwrap();
        let n = integrals.neutral_electrons();
        let state = integrals
            .mean_field("ghf", [n / 2, n - n / 2], &scf())
            .unwrap();
        assert!(state.converged);
        let (model, momentum) = state
            .bloch_model(
                &integrals,
                Some(r#"{"symmetry": true}"#),
                Representation::Dense,
            )
            .unwrap();
        let mut model = Arc::try_unwrap(model).ok().expect("one owner");
        assert!(model.spinor);
        let characters = model
            .crystal_point_symmetry
            .take()
            .expect("the Bloch spinors carry characters");
        assert_eq!(characters.kind, PointGroupKind::Crystal);
        assert_eq!(characters.n_orbitals(), 2 * model.m);
        // The bond is on the fourfold axis of the cell: the lifted quarter turn has the characters
        // `exp(+-i pi/4)` and `exp(+-3 i pi/4)`, and every character is a root of unity of order
        // at most eight.
        for row in &characters.characters {
            assert!(row
                .iter()
                .all(|c| (c.powu(8) - C64::new(1., 0.)).norm() < 1e-6));
        }
        println!("HCl Gamma spinors: generators {:?}", characters.labels);

        // The whole pool (no characters on the model), then the pruned one.
        let whole = model
            .problem_in(
                &ctx,
                "jordan_wigner",
                mandacaru_quantum::Space::Sector,
                false,
                true,
            )
            .unwrap();
        let mut whole_general = model
            .problem_in(
                &ctx,
                "jordan_wigner",
                mandacaru_quantum::Space::Sector,
                false,
                true,
            )
            .unwrap();
        whole_general
            .use_pool("spin-orbit-generalized", true)
            .unwrap();
        model.crystal_point_symmetry = Some(characters.clone());
        let options = ProblemOptions {
            bloch_momentum: Some(momentum),
            ..spinor_options()
        };
        // The pool `adapt-vqe` takes by default on a spinor model is the generalized one: the
        // pool is replaced after the characters pruned the first, and the record follows it.
        let pruned_general = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    pool: "spin-orbit-generalized".into(),
                    ..options.clone()
                },
            )
            .unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned_general.pool_pruning.clone()
        else {
            panic!("pruned: {:?}", pruned_general.pool_pruning)
        };
        println!(
            "generalized pool: {built} built, {dropped} dropped, {} kept",
            pruned_general.pool.len()
        );
        assert_eq!(built, whole_general.pool.len());
        assert_eq!(built - dropped, pruned_general.pool.len());
        assert!(dropped > 0);
        let kept_general: Vec<&str> = pruned_general
            .pool
            .iter()
            .map(|g| g.label.as_str())
            .collect();
        let (worst, _, _) = gradients_at_reference(&whole_general, &kept_general);
        assert!(worst < 1e-10, "generalized pool: gradient {worst:.3e}");
        let pruned = model.problem_with(&ctx, &options).unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned.pool_pruning.clone() else {
            panic!("the Bloch spinors are labeled: {:?}", pruned.pool_pruning)
        };
        // One pass (the characters with the momentum), counted from the pool as it stands: at one
        // k-point the momentum drops nothing, so it is the whole pool.
        assert_eq!(built, whole.pool.len());
        assert_eq!(built - dropped, pruned.pool.len());
        assert!(dropped > 0);
        // A label survives when, for every generator, the characters of the spinors it creates
        // times the conjugates of those it annihilates multiply to one.
        let conserves = |label: &str| {
            let inside = label.split_once('(').unwrap().1.trim_end_matches(')');
            let (annihilated, created) = inside.split_once("->").unwrap();
            let modes = |text: &str| -> Vec<usize> {
                text.split(',').map(|n| n.trim().parse().unwrap()).collect()
            };
            characters.characters.iter().all(|row| {
                let up: C64 = modes(created).iter().map(|&p| row[p]).product();
                let down: C64 = modes(annihilated).iter().map(|&p| row[p].conj()).product();
                (up * down - C64::new(1., 0.)).norm() < 1e-9
            })
        };
        let expected: Vec<&str> = whole
            .pool
            .iter()
            .map(|g| g.label.as_str())
            .filter(|label| conserves(label))
            .collect();
        let kept: Vec<&str> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
        println!(
            "HCl spinor crystal pool: {built} built, {dropped} dropped, {} kept",
            kept.len()
        );
        assert_eq!(kept, expected);
        let (worst, _, _) = gradients_at_reference(&whole, &kept);
        println!("worst pruned gradient {worst:.3e}");
        assert!(
            worst < 1e-10,
            "a pruned operator has a gradient {worst:.3e}"
        );
        let on_whole = whole.solve(&one_adapt_step(), None).unwrap();
        let on_pruned = pruned.solve(&one_adapt_step(), None).unwrap();
        assert_eq!(on_whole.labels, on_pruned.labels);
        assert!((on_whole.energy - on_pruned.energy).abs() < 1e-10);

        // A method that keeps the whole pool (it can look for excited states) says why and
        // leaves no characters on the problem, as for a molecule.
        let kept = model
            .problem_with(
                &ctx,
                &ProblemOptions {
                    whole_pool: Some("the method can look for excited states".into()),
                    ..options.clone()
                },
            )
            .unwrap();
        assert_eq!(kept.pool.len(), whole.pool.len());
        assert!(kept.point_symmetry.is_none());
        assert!(matches!(
            &kept.pool_pruning,
            Some(PoolPruning::Skipped(reason)) if reason.contains("excited states")
        ));
        // The labeled Bloch model has its orbitals turned: the analytic force and a density in
        // the reference's orbitals refuse it by name.
        let refused = model
            .require_reference_spinors("the analytic variational force of a spinor crystal")
            .unwrap_err();
        println!("labeled crystal: {refused}");
        assert!(refused.to_string().contains("is refused"), "{refused}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_labels_of_a_spinor_bloch_model_need_one_k_point_and_the_dense_tensor() {
    use mandacaru_math::Error;
    use mandacaru_molecular::periodic::symmetry::require_spinor_label_scope;
    assert!(require_spinor_label_scope(1, true).is_ok());
    let mesh = require_spinor_label_scope(2, true).unwrap_err();
    assert!(
        matches!(&mesh, Error::Unsupported(why) if why.contains("mesh 1 x 1 x 1")),
        "{mesh}"
    );
    // A double-factorized model has no tensor to test the characters on, whatever the mesh.
    for points in [1, 2] {
        let factorized = require_spinor_label_scope(points, false).unwrap_err();
        assert!(
            matches!(&factorized, Error::Unsupported(why) if why.contains("dense two-body")),
            "{factorized}"
        );
    }
}
