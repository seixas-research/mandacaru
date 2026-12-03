//! The block-sparse two-body transform of Bloch orbitals: the elements that break
//! crystal-momentum conservation, `k_p + k_q != k_r + k_s` modulo the mesh, are not computed. The
//! k-space model equals the full transform of its own orbitals, except for those elements, which
//! the full transform leaves as the round-off of a Coulomb factorization that is not exactly
//! translation invariant and the model leaves zero.
use crate::point_group_support::adapt_options;
use mandacaru_algebra::{CrystalMomentum, MomentumBlocks};
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, C64};
use mandacaru_molecular::{
    double_factorized::Representation, periodic::symmetry::symmetrize_degenerate_blocks, transform,
    MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::{model::ProblemOptions, ModelProblem, SolveOptions};
use nalgebra::DMatrix;
use std::collections::BTreeSet;
use std::time::Instant;

const BOHR: f64 = 0.529177210903;
pub(super) const PLAIN: &str = r#"{"name":"HAO"}"#;
const LARGER: &str = r#"{"name":"HAO","virtual_orbitals":1}"#;

/// The most the full transform may differ from the model (Hartree) with the minimal basis: the
/// leak of the Cholesky factorization of the grid Coulomb tensor between momentum blocks, which
/// the model leaves out. Measured 3e-15.
const CLOSE: f64 = 1e-12;
/// The same with a virtual orbital, whose leak is larger. Measured 3e-12 and 2e-11.
const LEAK: f64 = 1e-10;

fn bits(a: C64, b: C64) -> bool {
    a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
}

fn zero(a: C64) -> bool {
    a == C64::new(0., 0.)
}

/// The H2 dimer chain of `cells` primitive cells.
fn crystal(ctx: &Context, cells: usize, basis: &str) -> MolecularIntegrals {
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[2.4, 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    MolecularIntegrals::supercell(
        ctx,
        &primitive,
        [cells, 1, 1],
        basis,
        0.45 / BOHR,
        None,
        Precision::Float64,
    )
    .unwrap()
}

/// The closed-shell reference of the chain, a gapped insulator whose momentum blocks are the mesh
/// points `[0, cells)`.
pub(super) fn chain(ctx: &Context, cells: usize, basis: &str) -> (MolecularIntegrals, MeanField) {
    let integrals = crystal(ctx, cells, basis);
    let rhf = integrals
        .mean_field(
            "rhf",
            [cells, cells],
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(rhf.converged);
    (integrals, rhf)
}

/// The rule of the pools, `CrystalMomentum::conserves_modes`, is the rule of the Hamiltonian:
/// the selection reads it, so it allows exactly the quadruples that conserve momentum (and its
/// `targets` list exactly the allowed `s`), and keeps `1 / N_k` of the elements of a balanced
/// mesh. The labels are the mesh points `0, 1, 2` of a mesh of three, twice.
#[test]
fn the_selection_rule_is_the_one_the_pools_use() {
    let momentum = CrystalMomentum::new(
        [3, 1, 1],
        vec![
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
        ],
    )
    .unwrap();
    let blocks = MomentumBlocks::new([3, 1, 1], vec![0, 1, 2, 0, 1, 2]).unwrap();
    let n = blocks.orbitals();
    assert_eq!(n, momentum.orbital_k.len());
    let mut targets = Vec::new();
    let mut allowed = 0u64;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                blocks.targets(p, q, r, &mut targets);
                for s in 0..n {
                    let rule = momentum.conserves_modes(&[r, s], &[p, q]);
                    assert_eq!(blocks.allows(p, q, r, s), rule, "({p},{q},{r},{s})");
                    assert_eq!(targets.contains(&s), rule, "({p},{q},{r},{s})");
                    // Two elements are paired when their momentum transfers are opposite.
                    assert_eq!(
                        blocks.transfer(p, r) == blocks.opposite(blocks.transfer(q, s)),
                        rule,
                        "({p},{q},{r},{s})"
                    );
                    allowed += u64::from(rule);
                }
            }
        }
    }
    // Two orbitals per momentum on a mesh of three: a third of the elements.
    assert_eq!(allowed * 3, (n as u64).pow(4));
    // A point outside the mesh and a mesh with no points raise.
    assert!(MomentumBlocks::new([3, 1, 1], vec![3]).is_err());
    assert!(MomentumBlocks::new([0, 1, 1], vec![0]).is_err());
    // The rule of a subset of the orbitals is the rule of those orbitals; one outside raises.
    let subset = blocks.select(&[1, 2, 4]).unwrap();
    assert_eq!(subset.orbitals(), 3);
    assert_eq!(blocks.points(), 3);
    assert_eq!(subset.point(0), 1);
    assert_eq!(subset.point(1), 2);
    assert_eq!(subset.point(2), 1);
    assert!(subset.allows(0, 1, 0, 1) == blocks.allows(1, 2, 1, 2));
    assert!(blocks.select(&[6]).is_err());
}

/// Both forms of the tensor (the packed one of real orbitals and the dense one of complex orbitals)
/// keep every element the selection allows, bit for bit, and are zero elsewhere. The orbitals are
/// the atomic ones with labels made up for them: the test is of the mechanism, not of the physics.
#[test]
fn the_selected_transform_is_the_full_one_on_every_allowed_element() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let integrals = crystal(&ctx, 2, PLAIN);
    let eri = integrals.eri().unwrap();
    let blocks = MomentumBlocks::new([2, 1, 1], vec![0, 1, 0, 1]).unwrap();
    assert!(blocks.is_self_conjugate());
    let n = blocks.orbitals();
    let real = DMatrix::from_fn(n, n, |r, c| C64::new(f64::from(u8::from(r == c)), 0.));
    let complex = DMatrix::from_fn(n, n, |r, c| {
        if r == c {
            C64::new(0., 1.)
        } else {
            C64::new(0., 0.)
        }
    });
    for (orbitals, packed) in [(real, true), (complex, false)] {
        let full = transform::two_electron(&ctx, &eri, &orbitals).unwrap();
        let selected = transform::two_electron_in_blocks(&ctx, &eri, &orbitals, &blocks).unwrap();
        assert_eq!(full.is_packed(), packed);
        assert_eq!(selected.is_packed(), packed);
        let (mut kept, mut dropped) = (0u64, 0u64);
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let new = selected.get(p, q, r, s);
                        if blocks.allows(p, q, r, s) {
                            assert!(bits(new, full.get(p, q, r, s)), "({p},{q},{r},{s}): {new}");
                            kept += 1;
                        } else {
                            assert!(zero(new), "({p},{q},{r},{s}): {new}");
                            dropped += 1;
                        }
                    }
                }
            }
        }
        // Two orbitals at each of two momenta: half of the elements.
        assert_eq!(kept * 2, (n as u64).pow(4));
        assert_eq!(kept + dropped, (n as u64).pow(4));
    }
    // The packed tensor tests the rule at the representative of each orbit, which stands for the
    // orbit only when every momentum is its own negative: a mesh of three has an orbital at
    // k = 1 whose negative is 2, and the real orbitals refuse it by name.
    let real = DMatrix::from_fn(n, n, |r, c| C64::new(f64::from(u8::from(r == c)), 0.));
    let third = MomentumBlocks::new([3, 1, 1], vec![0, 1, 2, 0]).unwrap();
    assert!(!third.is_self_conjugate());
    let message = transform::two_electron_in_blocks(&ctx, &eri, &real, &third)
        .unwrap_err()
        .to_string();
    assert!(message.contains("its own negative"), "{message}");
}

/// The k-space model of a chain of `cells` cells equals the full transform of its own orbitals to
/// `bound` on every element. The point-group rotation of a degenerate `+k`, `-k` pair (three or
/// more momenta) keeps each orbital at its momentum, so the labels are the orbitals' true
/// momenta: every allowed element is the full transform's bit for bit, every other one exactly
/// zero, and the full transform of the orbitals has no element above 1e-6 that a label forbids.
fn bloch_hamiltonian_against_the_full_transform(cells: usize, basis: &str, bound: f64) {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, cells, basis);
    let started = Instant::now();
    let (model, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let selected_build = started.elapsed();
    let c = model.bloch_orbitals.as_ref().unwrap();
    let n = c.ncols();
    let eri = integrals.eri().unwrap();
    let started = Instant::now();
    let full = transform::four(&ctx, &eri, [c; 4]).unwrap();
    let full_build = started.elapsed();
    let two = model.two_body("the Bloch test").unwrap();
    // The rule the pools prune with: `k_p + k_q = k_r + k_s` of the labels of the model.
    let allows =
        |p: usize, q: usize, r: usize, s: usize| momentum.conserves_modes(&[r, s], &[p, q]);

    let (mut identical, mut worst, mut allowed) = (0u64, 0f64, 0u64);
    let (mut stale, mut stale_leak) = (BTreeSet::new(), 0f64);
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let old = full.as_slice()[((p * n + q) * n + r) * n + s];
                    let new = two.get(p, q, r, s);
                    identical += u64::from(bits(new, old));
                    worst = worst.max((new - old).norm());
                    if allows(p, q, r, s) {
                        assert!(bits(new, old), "({p},{q},{r},{s}): {new} against {old}");
                        allowed += 1;
                    } else {
                        assert!(zero(new), "({p},{q},{r},{s}): {new}");
                    }
                    if !allows(p, q, r, s) && old.norm() > 1e-6 {
                        stale.extend([p, q, r, s]);
                        stale_leak = stale_leak.max(old.norm());
                    }
                }
            }
        }
    }
    // The labels are those of the pure orbitals: a balanced mesh keeps `1 / N_k` of the elements.
    let total = (n as u64).pow(4);
    assert_eq!(allowed * cells as u64, total);
    let nk = cells as u64;
    eprintln!(
        "dense Bloch model, N_k = {nk}, n = {n} orbitals ({basis}): against the full \
         transform, largest difference {worst:.3e} ({identical} of {total} elements \
         bit-identical); elements computed {} of {total}; blocks of mesh points {} of {}; the \
         whole k-space model build {:.4} s (SCF excluded), the full transform alone {:.4} s; \
         orbitals whose label forbids an element above 1e-6 (stale labels): {stale:?}, largest \
         {stale_leak:.3e}",
        allowed,
        nk.pow(3),
        nk.pow(4),
        selected_build.as_secs_f64(),
        full_build.as_secs_f64(),
    );
    // What the model leaves out of the full transform is the leak of the Coulomb factorization
    // between momentum blocks (the elements the rule forbids).
    assert!(stale.is_empty(), "stale labels on orbitals {stale:?}");
    assert!(
        worst < bound,
        "the model differs from the full transform by {worst:e}"
    );
}

#[test]
fn the_bloch_hamiltonian_skips_the_momentum_forbidden_blocks_and_keeps_every_other_element() {
    bloch_hamiltonian_against_the_full_transform(3, PLAIN, CLOSE);
}

#[test]
fn the_bloch_hamiltonian_of_a_larger_basis_skips_the_forbidden_blocks_too() {
    bloch_hamiltonian_against_the_full_transform(3, LARGER, LEAK);
}

/// Two momenta (`k = 0` and the zone boundary) have no degenerate pair: nothing is rotated.
#[test]
fn a_two_point_chain_needs_no_rotation() {
    bloch_hamiltonian_against_the_full_transform(2, LARGER, LEAK);
}

/// Four momenta: `k = 1` and `k = 3` are degenerate, `k = 2` is not. The degenerate pair keeps
/// its two momenta.
#[test]
fn a_four_point_chain_keeps_its_degenerate_pair_at_its_momenta() {
    bloch_hamiltonian_against_the_full_transform(4, PLAIN, CLOSE);
}

/// The active-space route: five of the six orbitals of the three-point chain cut the degenerate
/// pair of the upper band (orbital 4 is kept, its partner is not), and the kept orbital is still
/// at one momentum. The tensor equals the full transform of the active columns.
#[test]
fn an_active_space_that_cuts_a_degenerate_pair_is_the_full_transform_of_its_orbitals() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 3, PLAIN);
    let (model, _) = rhf
        .bloch_model(&integrals, Some(r#"{"orbitals":5}"#), Representation::Dense)
        .unwrap();
    assert_eq!(model.orbital_indices, vec![0, 1, 2, 3, 4]);
    let all = model.bloch_orbitals.as_ref().unwrap();
    let active = DMatrix::from_fn(all.nrows(), 5, |r, c| all[(r, model.orbital_indices[c])]);
    let eri = integrals.eri().unwrap();
    let full = transform::four(&ctx, &eri, [&active; 4]).unwrap();
    let two = model.two_body("the active Bloch test").unwrap();
    let n = 5;
    let mut worst = 0f64;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let old = full.as_slice()[((p * n + q) * n + r) * n + s];
                    worst = worst.max((two.get(p, q, r, s) - old).norm());
                }
            }
        }
    }
    eprintln!(
        "active space of 5 orbitals cutting a degenerate pair: largest difference {worst:.3e}"
    );
    assert!(worst < CLOSE, "the active tensor differs by {worst:e}");
}

/// The rotation of a degenerate cluster with several columns at one momentum stays inside each
/// momentum. Four degenerate columns, two at each of two momenta; `swap` exchanges the two columns
/// of each momentum (an operation of the little group) and `cross` exchanges the momenta (what the
/// inversion does to `+k`, `-k`). With the momenta, `swap` is turned into eigenvectors inside each
/// momentum and `cross` is left out; without them `cross` is used too, and its eigenvectors are
/// standing waves of both momenta.
#[test]
fn a_cluster_with_several_columns_at_one_momentum_is_rotated_inside_it() {
    let momenta = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0]];
    let permutation = |image: [usize; 4]| {
        DMatrix::from_fn(4, 4, |r, c| {
            C64::new(f64::from(u8::from(image[c] == r)), 0.)
        })
    };
    let swap = permutation([1, 0, 3, 2]);
    let cross = permutation([2, 3, 0, 1]);
    let matrices = [swap.clone(), cross];
    let values = [0.; 4];
    let identity = DMatrix::<C64>::identity(4, 4);
    // The weight of the columns on the rows of the other momentum.
    let leak = |c: &DMatrix<C64>| {
        (0..4)
            .map(|column| {
                (0..4)
                    .filter(|&row| momenta[row] != momenta[column])
                    .map(|row| c[(row, column)].norm_sqr())
                    .sum::<f64>()
            })
            .fold(0f64, f64::max)
    };

    let mut kept = identity.clone();
    symmetrize_degenerate_blocks(&values, Some(&momenta), &mut kept, &matrices).unwrap();
    assert!((kept.adjoint() * &kept - &identity).norm() < 1e-12);
    assert!(
        leak(&kept) < 1e-24,
        "weight on another momentum {}",
        leak(&kept)
    );
    // Rotated: `swap` is diagonal in the new columns, and they are not the old ones.
    let diagonal = kept.adjoint() * &swap * &kept;
    for r in 0..4 {
        for c in (0..4).filter(|&c| c != r) {
            assert!(
                diagonal[(r, c)].norm() < 1e-12,
                "({r},{c}): {}",
                diagonal[(r, c)]
            );
        }
    }
    assert!((&kept - &identity).norm() > 0.1);

    let mut mixed = identity;
    symmetrize_degenerate_blocks(&values, None, &mut mixed, &matrices).unwrap();
    assert!(
        leak(&mixed) > 0.1,
        "the contrast is a rotation across momenta"
    );
}

/// The reflections of a cluster of two columns at one momentum, as a crystal offers them: a mirror
/// `M` across the chain and its image `-M` by the second mirror, each with its three translation
/// copies (the translation is a phase on one momentum). The rotation must turn the columns into
/// eigenvectors of `M`, whatever the weights the routine gives the operations: a sum that cancels
/// between the mirror and its image, or between the phases of the copies, would leave the basis to
/// the round-off of the operations.
#[test]
fn a_mirror_with_its_image_and_its_translation_copies_is_diagonal_after_the_rotation() {
    let momenta = [[1, 0, 0], [1, 0, 0]];
    let values = [0.; 2];
    // A reflection about an axis 30 degrees from the first column: the columns start off its
    // eigenbasis.
    let angle = std::f64::consts::PI / 6.;
    let (c, s) = (angle.cos(), angle.sin());
    let m = DMatrix::from_row_slice(
        2,
        2,
        &[
            C64::new(c, 0.),
            C64::new(s, 0.),
            C64::new(s, 0.),
            C64::new(-c, 0.),
        ],
    );
    let copies = |sign: f64| -> Vec<DMatrix<C64>> {
        (0..3)
            .map(|n| {
                let phase = C64::from_polar(sign, 2. * std::f64::consts::PI * f64::from(n) / 3.);
                &m * phase
            })
            .collect()
    };
    let identity = DMatrix::<C64>::identity(2, 2);
    let off_diagonal = |matrices: &[DMatrix<C64>]| {
        let mut coefficients = identity.clone();
        let mut all = vec![identity.clone()];
        all.extend_from_slice(matrices);
        symmetrize_degenerate_blocks(&values, Some(&momenta), &mut coefficients, &all).unwrap();
        assert!((coefficients.adjoint() * &coefficients - &identity).norm() < 1e-12);
        let turned = coefficients.adjoint() * &m * &coefficients;
        turned[(0, 1)].norm().max(turned[(1, 0)].norm())
    };
    let with_image: Vec<DMatrix<C64>> = copies(1.).into_iter().chain(copies(-1.)).collect();
    let alone = off_diagonal(&copies(1.));
    let with = off_diagonal(&with_image);
    println!(
        "mirror turned to its eigenvectors: off-diagonal element {alone:.2e} with its translation \
         copies, {with:.2e} with the image and its copies added"
    );
    assert!(alone < 1e-12, "the mirror and its copies leave {alone:e}");
    assert!(
        with < 1e-12,
        "the mirror, its image and copies leave {with:e}"
    );
}

/// The momentum pruning of the pool deletes only what cannot matter: on the three-point chain
/// (12 qubits, `N_k = 3`, whose `+k`, `-k` pairs are degenerate) the generators the labels prune
/// have no gradient on a state of zero crystal momentum, and the pruned pool reaches the energy
/// of the whole pool.
#[test]
fn the_momentum_pruned_pool_reaches_the_energy_of_the_whole_pool() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 3, PLAIN);
    let (model, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let full = model
        .problem(&ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let pruned = full.with_momentum(&momentum).unwrap();
    let kept: BTreeSet<&str> = pruned.pool.iter().map(|g| g.label.as_str()).collect();
    // The pool the momentum and the point characters of the model prune together.
    let both = model
        .problem_with(
            &ctx,
            &ProblemOptions {
                bloch_momentum: Some(momentum.clone()),
                ..adapt_options()
            },
        )
        .unwrap();
    let kept_both: BTreeSet<&str> = both.pool.iter().map(|g| g.label.as_str()).collect();
    eprintln!(
        "pool, N_k = 3: {} generators, {} kept by the momentum labels, {} by the momentum and the \
         point characters",
        full.pool.len(),
        pruned.pool.len(),
        both.pool.len()
    );
    assert!(kept_both.is_subset(&kept));

    // The gradients of the whole pool on the state after one growth step: a generator that
    // changes the crystal momentum has none there.
    let first = SolveOptions {
        adapt: true,
        max_growth: 1,
        ..Default::default()
    };
    let state = full.solve(&first, None).unwrap().state;
    let gradients = full.pool_gradients(&state, true).unwrap();
    let (mut lost, mut worst_lost, mut live, mut lost_both) = (0usize, 0f64, 0usize, 0usize);
    for (generator, &gradient) in full.pool.iter().zip(&gradients) {
        live += usize::from(gradient.abs() > 1e-8);
        if !kept.contains(generator.label.as_str()) && gradient.abs() > 1e-8 {
            lost += 1;
            worst_lost = worst_lost.max(gradient.abs());
        }
        lost_both +=
            usize::from(!kept_both.contains(generator.label.as_str()) && gradient.abs() > 1e-8);
    }
    eprintln!(
        "pool, N_k = 3: {live} generators have a gradient above 1e-8 on the state of one \
         growth step; {lost} of them are pruned by the labels (largest {worst_lost:.3e}), \
         {lost_both} by the labels and the point characters"
    );
    assert_eq!(lost_both, 0);

    let adapt = SolveOptions {
        adapt: true,
        max_growth: 10,
        gradient_tolerance: Some(1e-5),
        ..Default::default()
    };
    let e_full = full.solve(&adapt, None).unwrap().energy;
    let e_pruned = pruned.solve(&adapt, None).unwrap().energy;
    // The exact ground energy of the particle sector, which does not depend on the orbital basis.
    let basis = full.register("the exact reference").unwrap();
    let dense = full.hamiltonian.dense(&ctx, basis).unwrap();
    let d = basis.len();
    let matrix = DMatrix::from_fn(d, d, |r, c| dense.as_slice()[r * d + c]);
    let exact = matrix
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    eprintln!(
        "ADAPT, N_k = 3: whole pool {e_full:.10} Ha, momentum-pruned pool {e_pruned:.10} Ha, \
         difference {:.3e}; exact ground energy of the sector {exact:.10} Ha; point-group \
         characters kept on the model: {:?}",
        e_pruned - e_full,
        model
            .crystal_point_symmetry
            .as_ref()
            .map(|s| s.labels.clone()),
    );
    assert!(e_full > exact - 1e-9 && e_pruned > exact - 1e-9);
    assert_eq!(
        lost, 0,
        "the labels prune {lost} generators with a gradient"
    );
    assert!(
        (e_pruned - e_full).abs() < 1e-8,
        "the pruned pool reaches {e_pruned}, the whole pool {e_full}"
    );
}

#[test]
fn k_space_tapering_recovers_momentum_parity_and_preserves_fci_energy() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let (integrals, rhf) = chain(&ctx, 4, PLAIN);
    let active = r#"{"orbitals": 4, "method": "energy"}"#;
    let (model, momentum) = rhf
        .bloch_model(&integrals, Some(active), Representation::Dense)
        .unwrap();
    let untapered = model
        .problem_with(
            &ctx,
            &ProblemOptions {
                bloch_momentum: Some(momentum.clone()),
                taper: false,
                ..adapt_options()
            },
        )
        .unwrap();
    let tapered = model
        .problem_with(
            &ctx,
            &ProblemOptions {
                bloch_momentum: Some(momentum),
                taper: true,
                ..adapt_options()
            },
        )
        .unwrap();
    let taper_info = tapered
        .taper
        .as_ref()
        .expect("expected Z2 tapering on (4,1,1) k-space model");
    assert!(tapered.n_qubits() < untapered.n_qubits());
    assert!(
        taper_info.generators.len() >= 3,
        "expected momentum-parity + spin-parity generators, got {:?}",
        taper_info.generators
    );
    let ground_energy = |prob: &mandacaru_quantum::QuantumProblem| {
        let basis = prob.register("exact").unwrap();
        let dense = prob.hamiltonian.dense(&ctx, basis).unwrap();
        let d = basis.len();
        let matrix = DMatrix::from_fn(d, d, |r, c| dense.as_slice()[r * d + c]);
        matrix
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    };
    let e_untapered = ground_energy(&untapered);
    let e_tapered = ground_energy(&tapered);
    assert!(
        (e_tapered - e_untapered).abs() < 1e-10,
        "tapered {e_tapered} vs untapered {e_untapered}"
    );
}
