//! The time-reversal pairing of the screening's mesh vectors. A crystal whose only symmetry is
//! time reversal (a non-magnetic spinor crystal on `lda-fr` that keeps no space group) computes
//! the polarizability of `q` and derives the one of `-q` by conjugation, so a mesh axis of at
//! least three leaves fewer vectors to solve than the mesh holds. The result must be the
//! downfold of every vector solved on its own, to round-off, and the same bit for bit on any
//! number of threads. The case is the H2 chain with its second atom skewed (so no space group is
//! left), `SZ`, the full RPA at cutoff 2.0 on a 3 x 1 x 1 mesh: vectors 0, 1 and 2, of which 1
//! and 2 are partners. The chain's datasets come from `MANDACARU_PAW_PATH`.
use crate::wannier_downfold_support::{bits, chain_spinor_skewed, request};
use mandacaru_math::C64;
use mandacaru_periodic::wannier::downfold::{Downfolded, Request, Screening};

const MESH: [usize; 3] = [3, 1, 1];
const SKEW: [f64; 2] = [0.6, 0.4];

fn full_rpa(reduce: bool) -> Request {
    Request {
        screening: Some(Screening::Rpa),
        cutoff: Some(2.0),
        reduce,
        ..request(None)
    }
}

/// The largest `|a - b|` and the largest `|a|` over the entries of two blocks.
fn block_gap(a: &[C64], b: &[C64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0f64, 0f64), |(gap, scale), (x, y)| {
        (gap.max((x - y).norm()), scale.max(x.norm()))
    })
}

/// The largest gap of any block two downfolds of one crystal carry (the two-body and one-body
/// blocks, the Kohn-Sham matrix and the head), relative to the scale of the block.
fn compare(one: &Downfolded, other: &Downfolded) -> f64 {
    let (p, d) = (&one.problem, &other.problem);
    let mut worst = 0f64;
    let mut relative = |a: Vec<C64>, b: Vec<C64>| {
        let (gap, scale) = block_gap(&a, &b);
        assert!(scale > 0., "a block of zeros compares nothing");
        worst = worst.max(gap / scale);
    };
    for (a, b) in p.wannier.two_body.iter().zip(&d.wannier.two_body) {
        relative(a.to_vec(), b.to_vec());
    }
    for (a, b) in p.wannier.one_body.iter().zip(&d.wannier.one_body) {
        relative(a.iter().copied().collect(), b.iter().copied().collect());
    }
    for (a, b) in p.kohn_sham.iter().zip(&d.kohn_sham) {
        relative(a.iter().copied().collect(), b.iter().copied().collect());
    }
    let (head_one, head_other) = (p.dielectric_head.unwrap(), d.dielectric_head.unwrap());
    worst.max((head_one - head_other).abs() / head_other.abs())
}

#[test]
fn the_paired_vectors_give_the_downfold_of_every_vector_solved_on_its_own() {
    let (_ctx, wannier) = chain_spinor_skewed(MESH, SKEW, 1);
    assert!(wannier.crystal.time_reversal);
    let paired = wannier.downfold(&full_rpa(true)).unwrap();
    let direct = wannier.downfold(&full_rpa(false)).unwrap();

    // The branch is the one taken: time reversal pairs 1 with 2 and leaves 0 alone, no space
    // group is used, and the direct run solves all three vectors.
    let (reduced, whole) = (
        paired.q_reduction.clone().unwrap(),
        direct.q_reduction.clone().unwrap(),
    );
    assert_eq!(reduced.mesh, 3);
    assert_eq!((reduced.paired, reduced.computed), (2, 2), "{reduced:?}");
    assert_eq!(reduced.operations, 0, "{reduced:?}");
    assert_eq!((whole.paired, whole.computed), (3, 3), "{whole:?}");

    let worst = compare(&paired, &direct);
    // The case must exercise the screening: the screened interaction differs from the bare one
    // by a visible fraction of its scale, so a partner block that missed its conjugation would
    // show far above the gate.
    let bare = wannier.downfold(&request(None)).unwrap();
    let (screening, scale) = bare
        .problem
        .wannier
        .two_body
        .iter()
        .zip(&paired.problem.wannier.two_body)
        .fold((0f64, 0f64), |(gap, scale), (b, p)| {
            let (g, s) = block_gap(b, p);
            (gap.max(g), scale.max(s))
        });
    eprintln!(
        "paired against direct: {worst:.2e} relative; the screening moves V by {:.2e} of {scale:.3}",
        screening / scale
    );
    assert!(
        screening > 1e-2 * scale,
        "the screening is {screening:.2e} of {scale:.3}"
    );
    assert!(worst < 1e-11, "paired against direct: {worst:.2e}");
}

#[test]
fn the_paired_downfold_is_the_same_bit_for_bit_on_one_and_four_threads() {
    let (_ctx, one) = chain_spinor_skewed(MESH, SKEW, 1);
    let (ctx, four) = chain_spinor_skewed(MESH, SKEW, 4);
    let reference = bits(&one.downfold(&full_rpa(true)).unwrap());
    let before = ctx.workers_total();
    let folded = four.downfold(&full_rpa(true)).unwrap();
    // The two vectors the pairing computes ran on the lanes of the four-thread context.
    assert!(ctx.workers_total() > before, "no task went to a worker");
    assert_eq!(folded.q_reduction.as_ref().unwrap().computed, 2);
    assert!(reference.len() >= 4);
    assert_eq!(bits(&folded), reference);
}
