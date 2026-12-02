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
//!   keeps the whole pool, the analytic force and a density in the reference's orbitals, and a
//!   double-factorized tensor (without a calculation);
//! * the spinor Bloch model of a hydrogen chain and of an HCl chain on a mesh of three points,
//!   where `+k` and `-k` are degenerate and the inversion sends one to the other: every spinor
//!   keeps its momentum, the characters of the little group are the ones measured on the spinors
//!   (for the hydrogen chain, with operators built here), the pool is pruned to what the momentum
//!   and the characters allow, and the pruned and the whole pool reach the same energy.
//!
//! The HBr, HCl and chain tests need `MANDACARU_PAW_PATH`.
use crate::paw_molecular_support::{analytic_shells, molecule_with};
use crate::paw_supercell_support::{aligned_hydrogen_chain, cells_of, Primitive};
use crate::point_group_support::adapt_options;

use mandacaru_algebra::PointGroupKind;
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    double_factorized::Representation, paw::Arrays, MolecularIntegrals, ScfOptions,
};
use mandacaru_periodic::{
    description::Operations,
    setup::PeriodicSetup,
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
    adapt_steps(1)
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
fn the_labels_of_a_spinor_bloch_model_need_the_dense_tensor() {
    use mandacaru_math::Error;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-fr", true, &aligned_chain(), 1, [0.; 3]);
    let integrals =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [1, 1, 1], None).unwrap();
    let n = integrals.neutral_electrons();
    let state = integrals
        .mean_field("ghf", [n / 2, n - n / 2], &scf())
        .unwrap();
    assert!(state.converged);
    let symmetry = Some(r#"{"symmetry": true}"#);
    assert!(state
        .bloch_model(&integrals, symmetry, Representation::Dense)
        .is_ok());
    // A double-factorized model has no tensor to test the characters on, whatever the mesh.
    let factorized = state
        .bloch_model(
            &integrals,
            symmetry,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .err()
        .expect("the labels of a double-factorized spinor model are refused");
    assert!(
        matches!(&factorized, Error::Unsupported(why) if why.contains("dense two-body")),
        "{factorized}"
    );
}

/// The Pauli matrix of `axis`: the lifted half turn about it is `-i` times it.
fn pauli(axis: usize) -> [[C64; 2]; 2] {
    let (zero, one, i) = (C64::new(0., 0.), C64::new(1., 0.), C64::new(0., 1.));
    match axis {
        0 => [[zero, one], [one, zero]],
        1 => [[zero, -i], [i, zero]],
        _ => [[one, zero], [zero, -one]],
    }
}

/// `spin x 1` on the `2 m` spin-blocked frame functions.
fn on_spin(spin: &[[C64; 2]; 2], m: usize) -> DMatrix<C64> {
    DMatrix::from_fn(2 * m, 2 * m, |r, c| {
        if r % m == c % m {
            spin[r / m][c / m]
        } else {
            C64::new(0., 0.)
        }
    })
}

/// The annihilated and the created modes of an excitation label: `D(0,1->4,5)` is `([0, 1], [4, 5])`.
fn annihilated_and_created(label: &str) -> (Vec<usize>, Vec<usize>) {
    let inside = label.split_once('(').unwrap().1.trim_end_matches(')');
    let (annihilated, created) = inside.split_once("->").unwrap();
    let modes =
        |text: &str| -> Vec<usize> { text.split(',').map(|n| n.trim().parse().unwrap()).collect() };
    (modes(annihilated), modes(created))
}

/// The double-group labels of the spinor Bloch model of the chain `setup` makes on a mesh of three
/// points, `+k` and `-k` degenerate, with the active space `spec` (which asks for `symmetry`); the
/// unlabeled model of the same orbitals is `plain_spec`. Checks that hold for any system: every
/// spinor is an eigenvector of the translation with the phase of its momentum, the full transform
/// of the model's own orbitals has no element its labels or characters forbid, the exact ground
/// level is the unlabeled model's, the pruned pool is what the momentum and the characters allow,
/// every dropped generator has no gradient and the pruned pool reaches the whole pool's energy.
/// With `independent` (an `s`-only chain on its axis, where the lifted turns about the axis are the
/// spin matrices alone) the characters are also compared with operators built here, not by the
/// detection, and the operations of the detection are classified by what they do to a momentum.
fn check_spinor_chain(
    ctx: &Context,
    setup: PeriodicSetup,
    spec: &str,
    plain_spec: &str,
    independent: bool,
) {
    use mandacaru_molecular::{
        periodic::symmetry::{spinor_periodic_representations, supercell_detection},
        transform,
    };
    let started = std::time::Instant::now();
    {
        let points = 3usize;
        let integrals =
            MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), [points, 1, 1], None).unwrap();
        let electrons = integrals.neutral_electrons();
        let state = integrals
            .mean_field("ghf", [electrons / 2, electrons - electrons / 2], &scf())
            .unwrap();
        assert!(state.converged);
        let built = started.elapsed();
        let (model, momentum) = state
            .bloch_model(&integrals, Some(spec), Representation::Dense)
            .unwrap();
        let mut model = Arc::try_unwrap(model).ok().expect("one owner");
        let m = integrals.m();
        let n = 2 * model.m;
        assert!(model.spinor);
        let all = model.bloch_orbitals.clone().expect("the Bloch spinors");
        assert_eq!(all.shape(), (2 * m, 2 * m));
        let orbitals = all.select_columns(&model.orbital_indices);
        assert_eq!(orbitals.ncols(), n);
        let label_of = |p: usize| momentum.orbital_k[p][0].rem_euclid(points as i64) as usize;
        let negative = |k: usize| (points - k) % points;
        println!(
            "spinor chain, {points} cells, {n} active spinors of {}: setup and reference {:.1} \
             s; momentum of each active spinor {:?}; largest element of the spin-orbit term \
             {:.2e} Ha",
            2 * m,
            built.as_secs_f64(),
            (0..n).map(label_of).collect::<Vec<_>>(),
            mandacaru_molecular::spinor_dft::spin_orbit_term(&integrals)
                .unwrap()
                .expect("the spin-orbit term")
                .iter()
                .map(|c| c.norm())
                .fold(0f64, f64::max)
        );

        // The translation by one cell, a permutation of the frame functions.
        let cells = integrals
            .supercell
            .as_ref()
            .unwrap()
            .orbital_cells(&integrals.basis)
            .unwrap();
        let translation = DMatrix::from_fn(2 * m, 2 * m, |r, c| {
            let (up, down) = (r % m, c % m);
            let image = r / m == c / m
                && cells.cell[up] == (cells.cell[down] + 1) % points
                && cells.orbital[up] == cells.orbital[down];
            C64::new(f64::from(u8::from(image)), 0.)
        });
        let measure = |operator: &DMatrix<C64>| -> (Vec<C64>, f64) {
            let applied = operator * &orbitals;
            let mut residual = 0f64;
            let diagonal = (0..n)
                .map(|p| {
                    let d = (orbitals.column(p).adjoint() * applied.column(p))[(0, 0)];
                    residual = residual
                        .max((applied.column(p) - orbitals.column(p) * d).norm())
                        .max((d.norm() - 1.).abs());
                    d
                })
                .collect();
            (diagonal, residual)
        };

        // Every spinor is an eigenvector of the translation, with the phase of its own momentum:
        // `T` takes the Bloch sum of momentum `q` to `exp(-2 pi i q / N)` times itself.
        let (phases, residual) = measure(&translation);
        let momentum_error = (0..n)
            .map(|p| {
                let k = label_of(p) as f64 / points as f64;
                (phases[p] - C64::from_polar(1., -2. * std::f64::consts::PI * k)).norm()
            })
            .fold(0f64, f64::max);
        println!(
            "translation: eigenvector residual {residual:.2e}, phase against the momentum label \
             {momentum_error:.2e}"
        );
        assert!(residual < 1e-8 && momentum_error < 1e-8);

        let characters = model
            .crystal_point_symmetry
            .take()
            .expect("the Bloch spinors carry characters");
        assert_eq!(characters.kind, PointGroupKind::Crystal);
        assert_eq!(characters.n_orbitals(), n);
        println!(
            "characters: {:?}",
            characters
                .labels
                .iter()
                .zip(&characters.characters)
                .map(|(label, row)| format!(
                    "{label} {:?}",
                    row.iter()
                        .map(|c| format!("({:.2},{:.2})", c.re, c.im))
                        .collect::<Vec<_>>()
                ))
                .collect::<Vec<_>>()
        );

        // The characters attached to the model, each against the operators built here: some
        // translation times a Pauli matrix (or the identity) has these values on every spinor.
        if independent {
            let mut measured = Vec::new();
            let mut power = DMatrix::<C64>::identity(2 * m, 2 * m);
            // The lifted turns about each axis: the half turn is `-i` times the Pauli matrix, the
            // quarter turn `(1 -+ i sigma) / sqrt 2` (the cell is square across the chain).
            let quarter = |axis: usize, sign: f64| -> [[C64; 2]; 2] {
                let sigma = pauli(axis);
                std::array::from_fn(|r| {
                    std::array::from_fn(|c| {
                        (C64::new(f64::from(u8::from(r == c)), 0.)
                            - C64::new(0., sign) * sigma[r][c])
                            / 2f64.sqrt()
                    })
                })
            };
            for a in 0..points {
                let mut spins = vec![
                    ("1".to_string(), None),
                    ("sigma_x".to_string(), Some(pauli(0))),
                    ("sigma_y".to_string(), Some(pauli(1))),
                    ("sigma_z".to_string(), Some(pauli(2))),
                ];
                for (axis, letter) in ["x", "y", "z"].into_iter().enumerate() {
                    spins.push((format!("quarter_{letter}"), Some(quarter(axis, 1.))));
                    spins.push((
                        format!("quarter_{letter}_inverse"),
                        Some(quarter(axis, -1.)),
                    ));
                }
                for (name, spin) in spins {
                    let operator = match &spin {
                        Some(matrix) => &power * on_spin(matrix, m),
                        None => power.clone(),
                    };
                    let (diagonal, residual) = measure(&operator);
                    measured.push((format!("T^{a} {name}"), diagonal, residual));
                }
                power = &translation * &power;
            }
            for (name, _, residual) in &measured {
                println!("{name}: largest distance of a spinor from an eigenvector {residual:.2e}");
            }
            let mut axes_used = Vec::new();
            for (row, label) in characters.characters.iter().zip(&characters.labels) {
                let found: Vec<&str> = measured
                    .iter()
                    .filter(|(_, diagonal, residual)| {
                        *residual < 1e-8
                            && (0..n).all(|p| {
                                (row[p] * row[0].conj() - diagonal[p] * diagonal[0].conj()).norm()
                                    < 1e-8
                            })
                    })
                    .map(|(name, _, _)| name.as_str())
                    .collect();
                println!("character row {label}: measured as {found:?}");
                assert!(
                    !found.is_empty(),
                    "no operator built here has the row {label}"
                );
                axes_used.extend(
                    found
                        .iter()
                        .filter(|name| !name.ends_with(" 1"))
                        .map(|name| name.to_string()),
                );
            }
            assert!(
                !axes_used.is_empty(),
                "the characters hold the translation alone: no point operation survives"
            );

            // The operations of the detection: each sends every spinor to spinors of one momentum,
            // its own or its negative, and some do the second (the inversion): those are left out.
            let detection = supercell_detection(&integrals).unwrap();
            let representations =
                spinor_periodic_representations(&integrals, &detection, &orbitals).unwrap();
            let (mut keeps, mut flips) = (0usize, 0usize);
            for (name, u) in representations.labels.iter().zip(&representations.matrices) {
                let (mut crosses, mut lands_elsewhere) = (0f64, 0f64);
                for p in 0..n {
                    for q in 0..n {
                        let element = u[(p, q)].norm();
                        if label_of(p) != label_of(q) {
                            crosses = crosses.max(element);
                            if label_of(p) != negative(label_of(q)) {
                                lands_elsewhere = lands_elsewhere.max(element);
                            }
                        }
                    }
                }
                if crosses > 1e-6 {
                    flips += 1;
                } else {
                    keeps += 1;
                }
                println!(
                    "operation {name}: largest element between two momenta {crosses:.2e} (to \
                 anything but the negative: {lands_elsewhere:.2e})"
                );
                assert!(lands_elsewhere < 1e-6);
            }
            println!("operations: {keeps} keep every momentum, {flips} send k to -k");
            assert!(flips > 0 && keeps > 0);
        }

        // The full transform of the model's own orbitals (the model's tensor leaves out the
        // elements its labels forbid): no element above 1e-6 breaks the momentum or a character,
        // and the one-body operator keeps both.
        let eri = integrals.eri().unwrap();
        let mut full = vec![C64::new(0., 0.); n.pow(4)];
        for alpha in 0..2 {
            for beta in 0..2 {
                let ca = orbitals.rows(alpha * m, m).into_owned();
                let cb = orbitals.rows(beta * m, m).into_owned();
                let block = transform::four(ctx, &eri, [&ca, &cb, &ca, &cb]).unwrap();
                for (a, b) in full.iter_mut().zip(block.as_slice()) {
                    *a += b;
                }
            }
        }
        let broken = |p: usize, q: usize, r: usize, s: usize| -> f64 {
            let net = momentum.conserves_modes(&[r, s], &[p, q]);
            let phase = characters
                .characters
                .iter()
                .map(|row| {
                    (row[r] * row[s] * row[p].conj() * row[q].conj() - C64::new(1., 0.)).norm()
                })
                .fold(0f64, f64::max);
            if net {
                phase
            } else {
                f64::INFINITY
            }
        };
        let (mut worst_two, mut worst_one) = (0f64, 0f64);
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let value = full[((p * n + q) * n + r) * n + s].norm();
                        if value > 1e-6 && broken(p, q, r, s) > 1e-6 {
                            worst_two = worst_two.max(value);
                        }
                    }
                }
                let value = model.one.as_slice()[p * n + q].norm();
                let phase = characters
                    .characters
                    .iter()
                    .map(|row| (row[p].conj() * row[q] - C64::new(1., 0.)).norm())
                    .fold(0f64, f64::max);
                if value > 1e-6 && (label_of(p) != label_of(q) || phase > 1e-6) {
                    worst_one = worst_one.max(value);
                }
            }
        }
        println!(
            "largest element the labels forbid: two-body {worst_two:.2e} Ha, one-body \
             {worst_one:.2e} Ha"
        );
        assert!(worst_two < 1e-6 && worst_one < 1e-6);

        // The frame is a unitary turn inside each degenerate cluster of one momentum: the exact
        // ground energy is the unlabeled model's.
        let (plain, plain_momentum) = state
            .bloch_model(&integrals, Some(plain_spec), Representation::Dense)
            .unwrap();
        if independent {
            // The cluster of a momentum other than Gamma was turned: without the labels its
            // spinors are not all eigenvectors of the lifted half turn about the chain.
            let unlabeled = plain.bloch_orbitals.as_ref().unwrap();
            let half_turn = on_spin(&pauli(0), m);
            let unturned = (0..n)
                .filter(|&p| plain_momentum.orbital_k[p] != [0, 0, 0])
                .filter(|&p| {
                    let column = unlabeled.column(p);
                    let value = (column.adjoint() * &half_turn * column)[(0, 0)];
                    (&half_turn * column - column * value).norm() > 1e-3
                })
                .count();
            println!("spinors of a momentum other than Gamma the labels turned: {unturned}");
            assert!(unturned > 0);
        }
        let level = |m: &mandacaru_molecular::transform::Model| {
            lowest_level(&m.problem(ctx, "jordan_wigner", true, true, true).unwrap())
        };
        let (labeled, unlabeled) = (level(&model), level(&plain));
        println!("exact ground level: labeled {labeled:.12} Ha, unlabeled {unlabeled:.12} Ha");
        assert!((labeled - unlabeled).abs() < 1e-9);

        // The pools: the whole one, the one the momentum prunes, and the one the momentum and the
        // characters prune.
        let whole = model
            .problem_in(
                ctx,
                "jordan_wigner",
                mandacaru_quantum::Space::Sector,
                false,
                true,
            )
            .unwrap();
        let options = ProblemOptions {
            bloch_momentum: Some(momentum.clone()),
            ..spinor_options()
        };
        let by_momentum = model.problem_with(ctx, &options).unwrap();
        model.crystal_point_symmetry = Some(characters.clone());
        let pruned = model.problem_with(ctx, &options).unwrap();
        let Some(PoolPruning::Pruned { built, dropped, .. }) = pruned.pool_pruning.clone() else {
            panic!("the Bloch spinors are labeled: {:?}", pruned.pool_pruning)
        };
        println!(
            "pool: {} generators, {} kept by the momentum, {} by the momentum and the characters",
            whole.pool.len(),
            by_momentum.pool.len(),
            pruned.pool.len()
        );
        assert_eq!(built - dropped, pruned.pool.len());
        assert!(by_momentum.pool.len() <= whole.pool.len());
        assert!(pruned.pool.len() <= by_momentum.pool.len());
        if independent {
            // The characters drop generators the momentum alone keeps.
            assert!(by_momentum.pool.len() < whole.pool.len());
            assert!(pruned.pool.len() < by_momentum.pool.len());
        }
        let conserves = |label: &str| {
            let (annihilated, created) = annihilated_and_created(label);
            momentum.conserves_modes(&annihilated, &created)
                && characters.characters.iter().all(|row| {
                    let up: C64 = created.iter().map(|&p| row[p]).product();
                    let down: C64 = annihilated.iter().map(|&p| row[p].conj()).product();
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
        assert_eq!(kept, expected);

        // Every dropped generator has no gradient on the reference or on the state of one growth
        // step, and the pruned pool reaches the whole pool's energy.
        let kept_set: std::collections::BTreeSet<&str> = kept.iter().copied().collect();
        let (worst_reference, _, _) = gradients_at_reference(&whole, &kept);
        let grown = whole.solve(&adapt_steps(1), None).unwrap().state;
        let gradients = whole.pool_gradients(&grown, true).unwrap();
        let worst_grown = whole
            .pool
            .iter()
            .zip(&gradients)
            .filter(|(g, _)| !kept_set.contains(g.label.as_str()))
            .map(|(_, gradient)| gradient.abs())
            .fold(0f64, f64::max);
        let live = gradients.iter().filter(|g| g.abs() > 1e-8).count();
        let on_whole = whole.solve(&adapt_steps(4), None).unwrap();
        let on_pruned = pruned.solve(&adapt_steps(4), None).unwrap();
        println!(
            "dropped gradients: reference {worst_reference:.2e}, after one step {worst_grown:.2e} \
             ({live} live of {}); four ADAPT steps: whole pool {:.10} Ha, pruned pool {:.10} Ha, \
             difference {:.2e}; total {:.1} s",
            whole.pool.len(),
            on_whole.energy,
            on_pruned.energy,
            on_pruned.energy - on_whole.energy,
            started.elapsed().as_secs_f64()
        );
        assert!(worst_reference < 1e-10 && worst_grown < 1e-8);
        assert!((on_whole.energy - on_pruned.energy).abs() < 1e-8);
        assert!(on_whole.energy > labeled - 1e-9);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The hydrogen chain, whose spinors are spin states on functions the lifted turns about the chain
/// leave alone: the characters are compared with the spin matrices.
#[test]
fn the_double_group_labels_of_a_spinor_chain_hold_at_every_momentum_of_a_three_point_mesh() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-fr", true, &aligned_hydrogen_chain(), 1, [0.; 3]);
    check_spinor_chain(&ctx, setup, r#"{"symmetry": true}"#, "{}", true);
}

/// HCl on the same mesh, with the spin-orbit coupling of the chlorine `p` shell: four Kramers
/// pairs of the upper valence and lowest conduction bands, the nine below them frozen.
#[test]
fn the_double_group_labels_of_a_spinor_hydrogen_chloride_chain_hold_on_a_three_point_mesh() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-fr", true, &aligned_chain(), 1, [0.; 3]);
    check_spinor_chain(
        &ctx,
        setup,
        r#"{"symmetry": true, "frozen": [0,1,2,3,4,5,6,7,8], "orbitals": [9,10,11,12]}"#,
        r#"{"frozen": [0,1,2,3,4,5,6,7,8], "orbitals": [9,10,11,12]}"#,
        false,
    );
}
