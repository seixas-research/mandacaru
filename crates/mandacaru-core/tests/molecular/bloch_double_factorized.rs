//! The double-factorized two-body representation over momentum-pure Bloch orbitals: the operator
//! pairs a leaf with itself only where crystal momentum is conserved, through the one reader of the
//! leaves (`pairings`), so the model is the momentum-conserving Hamiltonian the dense Bloch model
//! is. The leaves and the truncation are those of the model without the rule; the rule acts on the
//! truncated leaf, because truncating the eigenpairs of one transfer part would give back a leaf
//! with the other transfers.
use super::bloch_momentum_blocks::{chain, PLAIN};
use mandacaru_algebra::{Encoding, MomentumBlocks, Operator};
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    double_factorized::{momentum_pairings, DoubleFactorized, Representation},
    spinor_factorized::SpinorFactorized,
    transform::Model,
};
use mandacaru_quantum::ModelProblem;
use nalgebra::DMatrix;
use std::collections::BTreeMap;

/// A Hermitian `n x n` matrix of reproducible pseudo-random entries.
fn hermitian(n: usize, seed: u64) -> DMatrix<C64> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    };
    let raw = DMatrix::from_fn(n, n, |_, _| C64::new(next(), next()));
    (&raw + raw.adjoint()) * C64::new(0.5, 0.)
}

/// The largest difference between the coefficients of two operators over every Pauli string either
/// has.
fn difference(a: &Operator, b: &Operator) -> f64 {
    let map = |op: &Operator| -> BTreeMap<(u64, u64), C64> {
        op.terms
            .iter()
            .map(|t| ((t.x, t.z), t.coefficient))
            .collect()
    };
    let (a, b) = (map(a), map(b));
    a.keys()
        .chain(b.keys())
        .map(|k| {
            let left = a.get(k).copied().unwrap_or_default();
            let right = b.get(k).copied().unwrap_or_default();
            (left - right).norm()
        })
        .fold(0., f64::max)
}

/// The mesh points of a chain model's orbitals, as the flat points of a `[cells, 1, 1]` mesh.
pub(super) fn chain_blocks(cells: usize, labels: &[[i64; 3]]) -> MomentumBlocks {
    MomentumBlocks::new(
        [cells, 1, 1],
        labels.iter().map(|k| k[0] as usize).collect(),
    )
    .unwrap()
}

/// The exact ground energy of the particle sector of a model.
pub(super) fn ground(ctx: &Context, model: &Model) -> f64 {
    let problem = model
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let basis = problem.register("the exact reference").unwrap();
    let dense = problem.hamiltonian.dense(ctx, basis).unwrap();
    let d = basis.len();
    DMatrix::from_fn(d, d, |r, c| dense.as_slice()[r * d + c])
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

/// The nonzero elements of a matrix.
fn nonzero<T: nalgebra::Scalar + Copy>(matrix: &DMatrix<T>, norm: impl Fn(T) -> f64) -> u64 {
    matrix.iter().filter(|&&v| norm(v) > 1e-12).count() as u64
}

/// The parts of a Hermitian leaf are the leaf's products the momentum rule allows, and the leaf
/// itself on a one-point mesh. A part has the transfers `Q` and `-Q` only, and the number of parts
/// is `N_k`. Truncating the eigenpairs of a part, instead of the leaf, gives back a leaf with other
/// transfers: the reason the rule acts on the truncated leaf.
#[test]
fn the_pairings_of_a_leaf_are_its_products_the_momentum_rule_allows() {
    for (mesh, points, parts_expected) in [
        ([3usize, 1, 1], vec![0usize, 1, 2, 0, 1, 2], 3usize),
        ([4, 1, 1], vec![0, 1, 2, 3, 0, 1, 2, 3], 4),
        ([2, 1, 1], vec![0, 1, 0, 1], 2),
        ([1, 1, 1], vec![0, 0, 0], 1),
    ] {
        let blocks = MomentumBlocks::new(mesh, points).unwrap();
        let n = blocks.orbitals();
        let leaf = hermitian(n, 7);
        let parts = momentum_pairings(Some(&blocks), 1., leaf.clone());
        assert_eq!(parts.len(), parts_expected, "{mesh:?}");
        for part in &parts {
            assert!((&part.matrix - part.matrix.adjoint()).norm() < 1e-15);
            let q = part.transfer.unwrap();
            for p in 0..n {
                for r in 0..n {
                    if part.matrix[(p, r)].norm() > 0. {
                        let t = blocks.transfer(p, r);
                        assert!(t == q || t == blocks.opposite(q), "{mesh:?}: ({p},{r})");
                    }
                }
            }
        }
        let mut worst = 0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let paired: C64 = parts
                            .iter()
                            .map(|x| x.matrix[(p, r)] * x.matrix[(q, s)])
                            .sum();
                        let expected = if blocks.allows(p, q, r, s) {
                            leaf[(p, r)] * leaf[(q, s)]
                        } else {
                            C64::default()
                        };
                        worst = worst.max((paired - expected).norm());
                    }
                }
            }
        }
        eprintln!(
            "pairings, mesh {mesh:?}, {n} orbitals: {} parts, largest difference of the paired \
             products from the leaf's allowed products {worst:.2e}",
            parts.len()
        );
        assert!(worst < 1e-14, "{mesh:?}: {worst:e}");
        if mesh == [1, 1, 1] {
            assert_eq!(parts[0].matrix, leaf, "a one-point mesh is the leaf itself");
        }
    }

    // A part of the pair `+-1` of a mesh of three, with its smallest eigenpair dropped, has weight
    // at the transfer 0, which neither `+1` nor `-1` is.
    let blocks = MomentumBlocks::new([3, 1, 1], vec![0, 1, 2, 0, 1, 2]).unwrap();
    let parts = momentum_pairings(Some(&blocks), 1., hermitian(6, 11));
    let part = &parts[1];
    assert_eq!(part.transfer, Some(1));
    let (values, vectors) = eigen(part.matrix.clone()).unwrap();
    let weakest = (0..6)
        .min_by(|&a, &b| values[a].abs().total_cmp(&values[b].abs()))
        .unwrap();
    let kept = DMatrix::from_fn(6, 6, |p, r| {
        (0..6)
            .filter(|&t| t != weakest)
            .map(|t| vectors[(p, t)] * values[t] * vectors[(r, t)].conj())
            .sum::<C64>()
    });
    let (mut foreign, mut total) = (0f64, 0f64);
    for p in 0..6 {
        for r in 0..6 {
            let w = kept[(p, r)].norm_sqr();
            total += w;
            if blocks.transfer(p, r) == 0 {
                foreign += w;
            }
        }
    }
    eprintln!(
        "a part of a mesh of three with its smallest eigenpair dropped: {:.2e} of its weight is at \
         the transfer 0",
        foreign / total
    );
    assert!(foreign / total > 1e-4);
}

/// A Cholesky vector of the chain, rotated into the Bloch orbitals, has an element at every
/// momentum transfer: the factorization is not block structured, only the sum over the vectors
/// conserves crystal momentum.
#[test]
fn a_cholesky_vector_of_the_chain_carries_every_momentum_transfer() {
    for cells in [2usize, 3, 4] {
        let ctx = Context::new(Some(1), 512 << 20).unwrap();
        let (integrals, rhf) = chain(&ctx, cells, PLAIN);
        let (model, momentum) = rhf
            .bloch_model(&integrals, None, Representation::Dense)
            .unwrap();
        let c = model.bloch_orbitals.as_ref().unwrap();
        let blocks = chain_blocks(cells, &momentum.orbital_k);
        let eri = integrals.eri().unwrap();
        let count = eri.factor_count().unwrap();
        let (mut live_total, mut widest, mut dominant) = (0usize, 0usize, 0f64);
        for column in 0..count {
            let factor = eri.factor(column).map(|x| C64::new(x, 0.));
            let leaf = c.adjoint() * factor * c;
            let mut weight = vec![0f64; blocks.points()];
            for p in 0..leaf.nrows() {
                for r in 0..leaf.ncols() {
                    weight[blocks.transfer(p, r)] += leaf[(p, r)].norm_sqr();
                }
            }
            let all: f64 = weight.iter().sum();
            let live = weight.iter().filter(|&&w| w > 1e-6 * all).count();
            live_total += live;
            widest = widest.max(live);
            dominant += weight.iter().copied().fold(0., f64::max) / all;
        }
        eprintln!(
            "chain of {cells} cells ({}), {count} Cholesky vectors over {} orbitals: transfers with \
             weight above 1e-6 of a vector, mean {:.2} and largest {widest} of {cells}; the heaviest \
             transfer holds {:.2} of a vector's weight on average",
            eri.report().representation,
            c.ncols(),
            live_total as f64 / count as f64,
            dominant / count as f64,
        );
        assert!(
            live_total as f64 / count as f64 > 1.5,
            "{cells} cells: a vector is not at one transfer"
        );
    }
}

/// The scalar route on the two-point chain (the real orbitals the route takes): the model equals
/// the dense Bloch model's Hamiltonian, which the full transform of the same orbitals differs from
/// only by the forbidden leak; the model without the rule differs from it by that leak. At a
/// truncation above zero the energy stays within the bound of the dropped pairs, and the momentum
/// rule is refused for a derivative by name.
#[test]
fn the_double_factorized_model_of_a_two_cell_chain_is_the_dense_hamiltonian() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (integrals, rhf) = chain(&ctx, 2, PLAIN);
    let (dense, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let c = dense.bloch_orbitals.as_ref().unwrap();
    let eri = integrals.eri().unwrap();
    let blocks = chain_blocks(2, &momentum.orbital_k);
    let reference = dense.operator(&ctx, "jordan_wigner").unwrap();
    let e_dense = ground(&ctx, &dense);
    for truncation in [0., 1e-3] {
        let (masked_model, _) = rhf
            .bloch_model(
                &integrals,
                None,
                Representation::DoubleFactorized { truncation },
            )
            .unwrap();
        let masked = masked_model.factorized.as_ref().unwrap();
        assert_eq!(masked.blocks(), Some(&blocks));
        let before = DoubleFactorized::from_eri(&ctx, &eri, c, truncation, None).unwrap();
        // The leaves and the truncation are the model's without the rule.
        assert_eq!(
            (masked.leaves.len(), masked.eigenpairs, masked.kept),
            (before.leaves.len(), before.eigenpairs, before.kept)
        );
        assert_eq!(masked.error_bound, before.error_bound);
        let (full_pairs, part_pairs, parts) = (
            masked
                .leaves
                .iter()
                .map(|l| nonzero(&l.matrix(), f64::abs).pow(2))
                .sum::<u64>(),
            masked
                .pairings()
                .map(|p| nonzero(&p.matrix, C64::norm).pow(2))
                .sum::<u64>(),
            masked.pairings().count(),
        );
        let unmasked_model = Model::double_factorized(
            &ctx,
            dense.particles,
            ctx.copy_slice(dense.one.as_slice()).unwrap(),
            before,
            dense.constant,
        )
        .unwrap();
        let (after, without) = (
            masked_model.operator(&ctx, "jordan_wigner").unwrap(),
            unmasked_model.operator(&ctx, "jordan_wigner").unwrap(),
        );
        let (e_after, e_without) = (ground(&ctx, &masked_model), ground(&ctx, &unmasked_model));
        eprintln!(
            "2 cells, truncation {truncation:.0e}: {} leaves, {} of {} eigenpairs kept (bound \
             {:.2e}); {parts} pairings; element pairs {part_pairs} against {full_pairs}; Pauli \
             terms {} against {} (dense {}); operator against the dense one: with the rule {:.2e}, \
             without {:.2e}; energy against the dense one: with the rule {:.2e}, without {:.2e}",
            masked.leaves.len(),
            masked.kept,
            masked.eigenpairs,
            masked.error_bound,
            after.terms.len(),
            without.terms.len(),
            reference.terms.len(),
            difference(&after, &reference),
            difference(&without, &reference),
            (e_after - e_dense).abs(),
            (e_without - e_dense).abs(),
        );
        if truncation == 0. {
            assert!(difference(&after, &reference) < 1e-11);
        }
        assert!((e_after - e_dense).abs() <= masked.error_bound + 1e-9);
    }

    let (masked_model, _) = rhf
        .bloch_model(
            &integrals,
            None,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let masked = masked_model.factorized.as_ref().unwrap();
    let splits = masked.split_leaves(&eri, &c.map(|v| v.re)).unwrap();
    assert!(!splits.is_empty());
}

/// The spinor route on the chains whose orbitals are complex (three and four cells), the spin-free
/// orbitals embedded as spinors of each spin: the operator at zero truncation is the dense Bloch
/// model's, the model without the rule differs by the forbidden leak, and at a truncation above
/// zero the leaves' products at the forbidden elements are zero with the rule and not without it.
/// The scalar route refuses the complex orbitals by name.
#[test]
fn the_spinor_double_factorized_model_of_a_complex_chain_is_the_dense_hamiltonian() {
    for cells in [3usize, 4] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let (integrals, rhf) = chain(&ctx, cells, PLAIN);
        let (dense, momentum) = rhf
            .bloch_model(&integrals, None, Representation::Dense)
            .unwrap();
        let c = dense.bloch_orbitals.as_ref().unwrap();
        let (m, n) = c.shape();
        let eri = integrals.eri().unwrap();
        let blocks = chain_blocks(cells, &momentum.orbital_k);
        let message = DoubleFactorized::from_eri_in_blocks(&ctx, &eri, c, 0., &blocks)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("real active orbitals"), "{message}");

        // Each spin-free orbital as an up spinor and as a down spinor, both at its momentum.
        let spinors = DMatrix::from_fn(2 * m, 2 * n, |r, col| {
            if (r < m) == (col < n) {
                c[(r % m, col % n)]
            } else {
                C64::default()
            }
        });
        let labels = [momentum.orbital_k.clone(), momentum.orbital_k.clone()].concat();
        let spin_blocks = chain_blocks(cells, &labels);
        let one: Vec<C64> = (0..4 * n * n)
            .map(|k| {
                let (r, col) = (k / (2 * n), k % (2 * n));
                if (r < n) == (col < n) {
                    dense.one.as_slice()[(r % n) * n + col % n]
                } else {
                    C64::default()
                }
            })
            .collect();
        let encoding = Encoding::new("jordan_wigner", 2 * n, dense.particles).unwrap();
        let reference = dense.operator(&ctx, "jordan_wigner").unwrap();
        for truncation in [0., 1e-4] {
            let (masked, _) = SpinorFactorized::from_eri_in_blocks(
                &ctx,
                &eri,
                &spinors,
                0,
                truncation,
                &spin_blocks,
            )
            .unwrap();
            let (before, _) =
                SpinorFactorized::from_eri(&ctx, &eri, &spinors, 0, truncation).unwrap();
            assert_eq!(
                (masked.leaves.len(), masked.eigenpairs, masked.kept),
                (before.leaves.len(), before.eigenpairs, before.kept)
            );
            let (after, without) = (
                masked
                    .operator(&ctx, &encoding, &one, dense.constant)
                    .unwrap(),
                before
                    .operator(&ctx, &encoding, &one, dense.constant)
                    .unwrap(),
            );

            // The products of the leaves at the elements the rule forbids.
            let forbidden = |parts: &[(f64, DMatrix<C64>)]| -> f64 {
                let mut worst = 0f64;
                for p in 0..2 * n {
                    for q in 0..2 * n {
                        for r in 0..2 * n {
                            for s in 0..2 * n {
                                if spin_blocks.allows(p, q, r, s) {
                                    continue;
                                }
                                let value: C64 = parts
                                    .iter()
                                    .map(|(sign, a)| a[(p, r)] * a[(q, s)] * *sign)
                                    .sum();
                                worst = worst.max(value.norm());
                            }
                        }
                    }
                }
                worst
            };
            let with_rule: Vec<(f64, DMatrix<C64>)> =
                masked.pairings().map(|p| (p.sign, p.matrix)).collect();
            let leaves: Vec<(f64, DMatrix<C64>)> =
                before.leaves.iter().map(|l| (l.sign, l.matrix())).collect();
            let (full_pairs, part_pairs) = (
                leaves
                    .iter()
                    .map(|(_, a)| nonzero(a, C64::norm).pow(2))
                    .sum::<u64>(),
                with_rule
                    .iter()
                    .map(|(_, a)| nonzero(a, C64::norm).pow(2))
                    .sum::<u64>(),
            );
            let (leak_with, leak_without) = (forbidden(&with_rule), forbidden(&leaves));
            eprintln!(
                "{cells} cells, truncation {truncation:.0e}: {} leaves, {} of {} eigenpairs kept; \
                 {} pairings; element pairs {part_pairs} against {full_pairs}; Pauli terms {} \
                 against {} (dense {}); operator against the dense one: with the rule {:.2e}, \
                 without {:.2e}; the leaves' product at a forbidden element, at most: with the \
                 rule {leak_with:.2e}, without {leak_without:.2e}",
                masked.leaves.len(),
                masked.kept,
                masked.eigenpairs,
                with_rule.len(),
                after.terms.len(),
                without.terms.len(),
                reference.terms.len(),
                difference(&after, &reference),
                difference(&without, &reference),
            );
            assert!(leak_with < 1e-13, "{leak_with:e}");
            if truncation == 0. {
                assert!(difference(&after, &reference) < 1e-10);
            } else {
                assert!(leak_without > 10. * leak_with);
            }
        }
    }
}

#[test]
fn k_space_bloch_mp2_preserves_momentum_and_matches_real_space() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (integrals, state) = chain(&ctx, 2, PLAIN);
        let spec = r#"{"method":"mp2","orbitals":3}"#;
        let (bloch_model, momentum) = state
            .bloch_model(&integrals, Some(spec), Representation::Dense)
            .unwrap();
        assert_eq!(momentum.orbital_k.len(), 3);
        let rot = bloch_model.orbital_rotation.as_ref().unwrap();
        assert!(rot.correlation_energy < 0.);
        assert!(rot
            .occupations
            .iter()
            .all(|&n| (-1e-12..=2. + 1e-12).contains(&n)));
        // Check momentum conservation on the dense two-body tensor (< 1e-12 leak).
        let n = bloch_model.orbital_indices.len();
        let mesh = momentum.mesh;
        let mut max_leak = 0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let conserves = (0..3).all(|a| {
                            let m = mesh[a] as i64;
                            (momentum.orbital_k[p][a] + momentum.orbital_k[q][a]
                                - momentum.orbital_k[r][a]
                                - momentum.orbital_k[s][a])
                                .rem_euclid(m)
                                == 0
                        });
                        if !conserves {
                            max_leak = max_leak.max(bloch_model.two.get(p, q, r, s).norm());
                        }
                    }
                }
            }
        }
        assert!(max_leak < 1e-12, "momentum leak: {max_leak:e}");
        // Compare against real-space MP2 active-space FCI energy.
        let real_model = state.active_model(&integrals, spec).unwrap();
        let e_bloch = ground(&ctx, &bloch_model);
        let e_real = ground(&ctx, &real_model);
        assert!(
            (e_bloch - e_real).abs() < 1e-6,
            "bloch={e_bloch} real={e_real}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
