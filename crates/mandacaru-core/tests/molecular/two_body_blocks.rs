//! The two-body tensor stored per pair class (`molecular::two_body`, `TwoBody::Blocked`): a real
//! tensor over orbitals labeled by an Abelian group (the irreps of a point group, or the crystal
//! momentum of Bloch orbitals) keeps one packed triangle for each class of the pair `(p, r)` and
//! reads every element of unequal classes as zero. The stored numbers are the packed numbers
//! bit for bit; the active-space build blocks a molecule's tensor by its point-group irreps only
//! when the orbitals and a sample of the integrals have the symmetry, and records why when not.
use crate::paw_forces_support::synthetic::{integrals, solve, Method};
use crate::point_group_support::{aligned_water, tilted_water};

use mandacaru_algebra::{Basis, BlockRule, Encoding, IrrepBlocks, MomentumBlocks};
use mandacaru_math::{Context, Error, C64};
use mandacaru_molecular::{
    integrals::Eri,
    transform::{self, Model},
    two_body::{TwoBodyBlocking, SKIPPED_BOUND, SKIPPED_SAMPLE},
    MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_paw::pair_leaves::PairCorrection;
use nalgebra::{DMatrix, SymmetricEigen};
use std::sync::Arc;

/// Deterministic numbers in `[-0.5, 0.5]`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn cholesky(ctx: &Context, m: usize, rank: usize, rng: &mut Rng) -> Eri {
    let pairs = m * (m + 1) / 2;
    let mut factors = ctx.allocate::<f64>(pairs * rank).unwrap();
    factors
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    Eri::Cholesky {
        m,
        rank,
        factors: mandacaru_math::storage::RealSamples::Float64(factors),
        residual: None,
        pivots: ctx.allocate::<usize>(rank).unwrap(),
    }
}

fn real_orbitals(m: usize, n: usize, rng: &mut Rng) -> DMatrix<C64> {
    DMatrix::from_fn(m, n, |_, _| C64::new(rng.next(), 0.))
}

#[test]
fn a_blocked_tensor_keeps_one_triangle_per_pair_class_and_the_packed_numbers_where_allowed() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(5);
    let (m, n) = (7, 6);
    let c = real_orbitals(m, n, &mut rng);
    let eri = cholesky(&ctx, m, 9, &mut rng);
    // Three orbitals of irrep 0, two of 1 and one of 2 (two generators): the pair classes hold
    // 10, 6, 3 and 2 pairs, so 55 + 21 + 6 + 3 = 85 of the 231 packed numbers are stored.
    let rule = IrrepBlocks::new(vec![0, 0, 0, 1, 1, 2], 2).unwrap();
    let whole = transform::two_electron(&ctx, &eri, &c).unwrap();
    let masked = transform::two_electron_in_blocks(&ctx, &eri, &c, &rule).unwrap();
    let before = ctx.memory_used();
    let (blocked, cut) = transform::two_electron_blocked(&ctx, &eri, &c, &rule).unwrap();
    // The tensor holds exactly its reservation, the index tables included.
    assert_eq!(ctx.memory_used() - before, blocked.stored_bytes());
    assert!(blocked.is_blocked() && blocked.is_packed() && !whole.is_blocked());
    assert_eq!(blocked.stored_numbers(), 85);
    assert_eq!((cut.stored, cut.packed, cut.occupied_classes), (85, 231, 4));
    eprintln!(
        "{n} orbitals, 4 classes: {} of {} numbers; {} bytes against {} packed and {} dense",
        cut.stored,
        cut.packed,
        blocked.stored_bytes(),
        whole.stored_bytes(),
        16 * n * n * n * n
    );

    let mut largest_forbidden = 0f64;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let (b, w, k) = (
                        blocked.get(p, q, r, s),
                        whole.get(p, q, r, s),
                        masked.get(p, q, r, s),
                    );
                    if rule.allows(p, q, r, s) {
                        // The stored number is the packed number, and the masked packed one.
                        assert_eq!(b.re, w.re, "({p}{q}{r}{s})");
                        assert_eq!(b.re, k.re, "({p}{q}{r}{s})");
                    } else {
                        assert_eq!(b, C64::default(), "({p}{q}{r}{s})");
                        assert_eq!(k, C64::default(), "({p}{q}{r}{s})");
                        largest_forbidden = largest_forbidden.max(w.norm());
                    }
                }
            }
        }
    }
    // The 146 forbidden representatives are few enough to be summed once each, so the measure of
    // what was left out is exact: the transformed factors' own sum, nonzero on these unadapted
    // orbitals, equal to the largest forbidden element up to the round-off between the
    // positions of an orbit.
    assert!(cut.exhaustive);
    assert_eq!(cut.sampled, 231 - 85);
    assert!(cut.largest_skipped > 1e-3, "{:.3e}", cut.largest_skipped);
    assert!(
        (cut.largest_skipped - largest_forbidden).abs() < 1e-12,
        "{:.3e} against {largest_forbidden:.3e}",
        cut.largest_skipped
    );

    // A sub-tensor of a blocked tensor is blocked, over the classes of its own pairs.
    let chosen = [4, 0, 2, 5];
    let sub = blocked.select(&ctx, &chosen).unwrap();
    assert!(sub.is_blocked() && sub.n() == 4);
    let dense = sub.dense(&ctx).unwrap();
    for a in 0..4 {
        for b in 0..4 {
            for c2 in 0..4 {
                for d in 0..4 {
                    let expected = blocked.get(chosen[a], chosen[b], chosen[c2], chosen[d]);
                    assert_eq!(sub.get(a, b, c2, d), expected);
                    assert_eq!(dense[((a * 4 + b) * 4 + c2) * 4 + d], expected);
                }
            }
        }
    }
    assert!(blocked.max_norm() > 0. && blocked.max_imaginary() == 0.);
}

#[test]
fn the_momentum_rule_and_the_irrep_rule_share_the_one_selection_mechanism() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(9);
    let (m, n) = (7, 6);
    let c = real_orbitals(m, n, &mut rng);
    let eri = cholesky(&ctx, m, 9, &mut rng);
    // The momenta 0 and 1 of a mesh of two are their own negatives, so real orbitals can sit at
    // them; the rule is `k_p + k_q = k_r + k_s`, and its classes are the pair's momentum transfer.
    let rule = MomentumBlocks::new([2, 1, 1], vec![0, 0, 1, 1, 0, 1]).unwrap();
    let masked = transform::two_electron_in_blocks(&ctx, &eri, &c, &rule).unwrap();
    let (blocked, cut) = transform::two_electron_blocked(&ctx, &eri, &c, &rule).unwrap();
    assert!(blocked.is_blocked() && !masked.is_blocked());
    assert!(cut.stored < cut.packed, "{cut:?}");
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    assert_eq!(
                        blocked.get(p, q, r, s),
                        masked.get(p, q, r, s),
                        "({p}{q}{r}{s})"
                    );
                }
            }
        }
    }

    // A momentum that is not its own negative makes a real orbital complex: refused by name.
    let thirds = MomentumBlocks::new([3, 1, 1], vec![0, 1, 2, 0, 1, 2]).unwrap();
    let refusal = transform::two_electron_blocked(&ctx, &eri, &c, &thirds)
        .expect_err("a mesh of three has momenta that are not their own negatives");
    assert!(
        refusal.to_string().contains("its own negative"),
        "{refusal}"
    );
    // A rule over other orbitals than the tensor's is refused too.
    let short = IrrepBlocks::new(vec![0, 1, 0], 1).unwrap();
    assert!(transform::two_electron_blocked(&ctx, &eri, &c, &short).is_err());

    // Integrals that are a packed table have no factors to restrict: unsupported, by name.
    let pairs = m * (m + 1) / 2;
    let mut values = ctx.allocate::<f64>(pairs * (pairs + 1) / 2).unwrap();
    values
        .as_mut_slice()
        .iter_mut()
        .for_each(|v| *v = rng.next());
    let table = Eri::Packed { m, values };
    let irreps = IrrepBlocks::new(vec![0, 0, 0, 1, 1, 2], 2).unwrap();
    let error = transform::two_electron_blocked(&ctx, &table, &c, &irreps)
        .expect_err("a packed table cannot be restricted");
    assert!(
        matches!(&error, Error::Unsupported(text) if text.contains("irrep-selected")),
        "{error}"
    );
    // Complex orbitals are not stored blocked.
    let complex = DMatrix::from_fn(m, n, |i, j| C64::new(rng.next(), 0.1 * (i + j) as f64));
    assert!(matches!(
        transform::two_electron_blocked(&ctx, &eri, &complex, &irreps),
        Err(Error::Unsupported(_))
    ));
}

fn augmented(ctx: &Context, m: usize, rng: &mut Rng) -> Eri {
    let leaves = (0..3)
        .map(|k| {
            let a = DMatrix::from_fn(m, m, |_, _| rng.next());
            (
                0.3 / (k + 1) as f64 * if k == 1 { -1. } else { 1. },
                0.5 * (&a + a.transpose()),
            )
        })
        .collect();
    Eri::Augmented {
        m,
        base: Arc::new(cholesky(ctx, m, 5, rng)),
        correction: Arc::new(PairCorrection::dense_only(leaves, ctx.reserve(0).unwrap())),
    }
}

#[test]
fn the_augmented_route_blocks_like_the_cholesky_one() {
    // The route of a PAW molecule: the base factors and the augmentation leaves go through the
    // same loop, and every stored number is the packed one.
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let mut rng = Rng(21);
    let (m, n) = (7, 6);
    let c = real_orbitals(m, n, &mut rng);
    let eri = augmented(&ctx, m, &mut rng);
    let rule = IrrepBlocks::new(vec![0, 0, 0, 1, 1, 2], 2).unwrap();
    let whole = transform::two_electron(&ctx, &eri, &c).unwrap();
    let before = ctx.memory_used();
    let (blocked, cut) = transform::two_electron_blocked(&ctx, &eri, &c, &rule).unwrap();
    assert_eq!(ctx.memory_used() - before, blocked.stored_bytes());
    assert!(blocked.is_blocked() && cut.stored == 85 && cut.exhaustive);
    let mut largest_forbidden = 0f64;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let (b, w) = (blocked.get(p, q, r, s), whole.get(p, q, r, s));
                    if rule.allows(p, q, r, s) {
                        assert_eq!(b.re, w.re, "({p}{q}{r}{s})");
                    } else {
                        assert_eq!(b, C64::default(), "({p}{q}{r}{s})");
                        largest_forbidden = largest_forbidden.max(w.norm());
                    }
                }
            }
        }
    }
    assert!((cut.largest_skipped - largest_forbidden).abs() < 1e-12);
}

fn ground(ctx: &Context, model: &Model) -> f64 {
    let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
    let basis = Basis::new(ctx, &encoding, true).unwrap();
    let operator = model.operator(ctx, "jordan_wigner").unwrap();
    let d = basis.len();
    let dense = operator.dense(ctx, &basis).unwrap();
    let matrix = DMatrix::from_fn(d, d, |i, j| dense.as_slice()[i * d + j].re);
    SymmetricEigen::new(matrix).eigenvalues.min()
}

/// What a blocked model leaves of its twin built without symmetry (the whole packed tensor of the
/// same orbitals).
struct Comparison {
    allowed: usize,
    forbidden: usize,
    largest_forbidden: f64,
}

fn compare(blocked: &Model, twin: &Model) -> Comparison {
    assert_eq!(blocked.orbital_indices, twin.orbital_indices);
    let irreps = blocked.orbital_irreps.as_ref().expect("symmetry is on");
    let labels: Vec<usize> = blocked
        .orbital_indices
        .iter()
        .map(|&p| irreps.orbital[p].as_ref().expect("a signature").bits())
        .collect();
    let n = blocked.m;
    let mut out = Comparison {
        allowed: 0,
        forbidden: 0,
        largest_forbidden: 0.,
    };
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let (b, w) = (blocked.two.get(p, q, r, s), twin.two.get(p, q, r, s));
                    if labels[p] ^ labels[q] ^ labels[r] ^ labels[s] == 0 {
                        // Allowed: the stored number is the whole packed tensor's, bit for bit.
                        assert_eq!(b.re, w.re, "allowed ({p}{q}{r}{s})");
                        out.allowed += 1;
                    } else {
                        assert_eq!(b, C64::default(), "forbidden ({p}{q}{r}{s})");
                        out.largest_forbidden = out.largest_forbidden.max(w.norm());
                        out.forbidden += 1;
                    }
                }
            }
        }
    }
    out
}

/// The blocked model of the active space `spec` (symmetry on) beside its twin without symmetry,
/// the numbers of the comparison printed.
fn report(
    label: &str,
    ctx: &Context,
    base: &MolecularIntegrals,
    state: &MeanField,
    spec: &str,
    twin_spec: &str,
    with_ground: bool,
) -> (Model, Model, Comparison) {
    let blocked = state.active_model(base, spec).unwrap();
    let twin = state.active_model(base, twin_spec).unwrap();
    let Some(TwoBodyBlocking::Blocked(cut)) = blocked.two_body_blocking.clone() else {
        panic!("{label}: not blocked: {:?}", blocked.two_body_blocking)
    };
    assert!(blocked.two.is_blocked() && !twin.two.is_blocked());
    assert!(twin.two_body_blocking.is_none());
    let comparison = compare(&blocked, &twin);
    let irreps = blocked.orbital_irreps.as_ref().unwrap();
    let n = blocked.m;
    eprintln!(
        "{label}: {n} orbitals, subgroup {} (order {}), violation {:.2e}; {} of {} numbers \
         stored in {} irrep blocks; bytes: blocked {} (numbers {}), packed {}, dense {}; \
         {} allowed and {} forbidden elements; largest forbidden element {:.3e} Ha, measured \
         {:.3e} Ha over {} elements ({}); products per factor {} against {}",
        irreps.subgroup,
        irreps.order,
        irreps.violation,
        cut.stored,
        cut.packed,
        cut.occupied_classes,
        blocked.two.stored_bytes(),
        8 * cut.stored,
        twin.two.stored_bytes(),
        16 * n * n * n * n,
        comparison.allowed,
        comparison.forbidden,
        comparison.largest_forbidden,
        cut.largest_skipped,
        cut.sampled,
        if cut.exhaustive { "all" } else { "a sample" },
        cut.stored + cut.sampled,
        cut.packed
    );
    assert!(cut.largest_skipped <= SKIPPED_BOUND);
    assert!(comparison.largest_forbidden <= SKIPPED_BOUND);
    if with_ground {
        let energy = ground(ctx, &blocked);
        let twin_energy = ground(ctx, &twin);
        eprintln!(
            "{label}: ground energy {energy:.12} against {twin_energy:.12} (difference {:.2e})",
            (energy - twin_energy).abs()
        );
        assert!((energy - twin_energy).abs() < 1e-10);
    }
    (blocked, twin, comparison)
}

const WATER_BLOCKED: &str = r#"{"frozen": [0], "orbitals": [1, 2, 3, 4, 5, 6], "symmetry": true}"#;
const WATER_TWIN: &str = r#"{"frozen": [0], "orbitals": [1, 2, 3, 4, 5, 6]}"#;

#[test]
fn aligned_water_stores_its_active_tensor_per_irrep_at_both_scf_tolerances() {
    // The aligned HAO water of the resolved 0.20 Angstrom grid (frozen oxygen 1s, six active
    // orbitals A1 B1 B2 A1 B1 A1 in C2v): the blocked tensor stores the allowed numbers only,
    // each the unblocked packed number, and the forbidden elements the twin holds are noise.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        for (name, tolerance) in [("tight", Some(1e-12)), ("default", None)] {
            let options = tolerance.map_or_else(ScfOptions::default, |tolerance| ScfOptions {
                tolerance,
                ..Default::default()
            });
            let state = base.mean_field("rhf", [5, 5], &options).unwrap();
            assert!(state.converged);
            let (blocked, twin, comparison) = report(
                &format!("water, {name} SCF"),
                &ctx,
                &base,
                &state,
                WATER_BLOCKED,
                WATER_TWIN,
                true,
            );
            // Three A1, a B pair and a lone B of the other plane: the pair classes hold 10, 6,
            // 3 and 2 pairs, so 85 of the 231 packed numbers are stored.
            assert_eq!(blocked.two.stored_numbers(), 85);
            assert_eq!(twin.two.stored_numbers(), 231);
            assert_eq!(comparison.allowed + comparison.forbidden, 6 * 6 * 6 * 6);
            // Its 146 forbidden representatives are all summed, so the measure is exact.
            let Some(TwoBodyBlocking::Blocked(cut)) = &blocked.two_body_blocking else {
                unreachable!("report asserted it is blocked")
            };
            assert!(cut.exhaustive && cut.sampled == 146);
            assert!((cut.largest_skipped - comparison.largest_forbidden).abs() < 1e-15);
            let text = blocked.two_body_blocking.as_ref().unwrap().summary();
            assert!(
                text.starts_with(&format!(
                    "{} of {} numbers stored in ",
                    blocked.two.stored_numbers(),
                    twin.two.stored_numbers()
                )),
                "{text}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn water_turned_off_the_grid_axes_is_not_blocked_and_the_run_log_says_why() {
    // A turned water is symmetric only to the grid's quadrature error: its operations are not
    // exactly unitary on the grid, or its orbitals are no eigenvectors. The tensor is built
    // whole, and the record names the reason; no element is dropped.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = tilted_water(&ctx, 0.20, 0.3);
        let state = base
            .mean_field("rhf", [5, 5], &ScfOptions::default())
            .unwrap();
        assert!(state.converged);
        let model = state.active_model(&base, WATER_BLOCKED).unwrap();
        let twin = state.active_model(&base, WATER_TWIN).unwrap();
        let Some(TwoBodyBlocking::Whole(reason)) = model.two_body_blocking.clone() else {
            panic!(
                "a turned water is not blocked: {:?}",
                model.two_body_blocking
            )
        };
        eprintln!(
            "turned water: {}",
            model.two_body_blocking.as_ref().unwrap().summary()
        );
        assert!(!model.two.is_blocked() && model.two.is_packed());
        assert!(!reason.is_empty());
        for p in 0..6 {
            for q in 0..6 {
                for r in 0..6 {
                    for s in 0..6 {
                        assert_eq!(model.two.get(p, q, r, s), twin.two.get(p, q, r, s));
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_coarse_grid_water_whose_scf_state_breaks_its_mirrors_is_not_blocked() {
    // The 0.35 Angstrom grid: the closed-shell state breaks both C2v mirrors and keeps only C2, so
    // its orbitals are no eigenvectors of the mirrors. Measured: the selection itself refuses it
    // (a reference that mixes occupied and virtual orbitals in one multiplet), before any tensor
    // is built, so the gate is never reached; were the selection to accept it, the gate names the
    // orbitals without a signature and no element is dropped.
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.35);
        let state = base
            .mean_field("rhf", [5, 5], &ScfOptions::default())
            .unwrap();
        assert!(state.converged);
        match state.active_model(&base, WATER_BLOCKED) {
            Ok(model) => {
                let blocking = model.two_body_blocking.clone();
                eprintln!("coarse water: selected; {blocking:?}");
                assert!(!model.two.is_blocked());
                assert!(matches!(blocking, Some(TwoBodyBlocking::Whole(_))));
            }
            Err(error) => {
                eprintln!("coarse water: refused by the selection: {error}");
                assert!(
                    error
                        .to_string()
                        .contains("mixes occupied and virtual orbitals"),
                    "{error}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Linear H4: its sigma orbitals and the virtual pi pairs, in the exact D2h subgroup of D*h.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

#[test]
fn a_linear_chain_stores_its_tensor_in_the_classes_of_its_d2h_subgroup() {
    // The chain's orbitals fall in the irreps of the order-eight group D2h (sigma_g and sigma_u,
    // and the pi pairs, which the subgroup splits into two irreps each), so the tensor holds
    // more than the two classes a plain C2v-like molecule would give.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let state = solve(&base, Method::Hf("rhf"), [2, 2]);
        let m = state.model_orbitals.ncols();
        let list = (0..m).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        let (blocked, twin, comparison) = report(
            "H4 chain",
            &ctx,
            &base,
            &state,
            &format!(r#"{{"orbitals": [{list}], "symmetry": true}}"#),
            &format!(r#"{{"orbitals": [{list}]}}"#),
            false,
        );
        let irreps = blocked.orbital_irreps.as_ref().unwrap();
        assert_eq!((irreps.subgroup.as_str(), irreps.order), ("D2h", 8));
        assert!(blocked.two.stored_numbers() < twin.two.stored_numbers() / 2);
        assert_eq!(comparison.allowed + comparison.forbidden, m * m * m * m);
        // 7872 forbidden representatives: the measure is a sample of 512, and fewer products per
        // factor than the unblocked 9316.
        let Some(TwoBodyBlocking::Blocked(cut)) = &blocked.two_body_blocking else {
            unreachable!("report asserted it is blocked")
        };
        assert!(!cut.exhaustive && cut.sampled == SKIPPED_SAMPLE);
        assert!(cut.stored + cut.sampled < cut.packed / 4);
    }
    assert_eq!(ctx.memory_used(), 0);
}
