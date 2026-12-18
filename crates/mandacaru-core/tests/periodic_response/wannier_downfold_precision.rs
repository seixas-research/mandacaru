//! The Wannier downfold (the fragment's one-body block, density matrix and Coulomb integrals, and
//! the constrained RPA screening) in the scalar of the crystal's precision. A float64 crystal is
//! the arithmetic it always was: each test prints the bits of its results, so a change of the code
//! that must not move them shows the same line before and after. A float32 crystal runs the
//! downfold in float32 and follows the float64 one of the same cell with the measured differences
//! printed. Needs `MANDACARU_PAW_PATH`.
use crate::wannier_downfold_support::{
    chain, chain_in_precision, chain_set, chain_symmetric, chain_with, request,
};
use mandacaru_math::C64;
use mandacaru_periodic::wannier::{
    downfold::{CoulombBox, Downfolded, Request, Screening},
    setup::Wannier,
};

/// A running hash of the bit patterns of a downfolded problem: the interaction and the one-body
/// blocks, the density matrices and the dielectric head when the interaction is screened.
fn hash(folded: &Downfolded) -> u64 {
    let problem = &folded.problem;
    let mut out: Vec<u64> = vec![];
    let mut push = |z: &C64| out.extend([z.re.to_bits(), z.im.to_bits()]);
    for matrix in &problem.wannier.two_body {
        matrix.iter().for_each(&mut push);
    }
    for matrix in problem
        .wannier
        .one_body
        .iter()
        .chain(&problem.kohn_sham)
        .chain(&problem.density_matrix)
    {
        matrix.iter().for_each(&mut push);
    }
    out.push(problem.dielectric_head.map_or(0, f64::to_bits));
    out.iter().fold(0u64, |h, b| h.rotate_left(7) ^ b)
}

fn screened(screening: Screening) -> Request {
    Request {
        screening: Some(screening),
        cutoff: Some(2.0),
        ..request(Some(vec![(0, [0; 3])]))
    }
}

#[test]
fn float64_downfold_bits_of_the_h2_chain_bare_screened_and_isolated() {
    let (_ctx, wannier) = chain([3, 1, 1]);
    let bare = wannier.downfold(&request(None)).unwrap();
    println!("bits H2 chain bare: {:016x}", hash(&bare));
    for (name, screening) in [("rpa", Screening::Rpa), ("crpa", Screening::Crpa)] {
        let folded = wannier.downfold(&screened(screening)).unwrap();
        println!("bits H2 chain {name}: {:016x}", hash(&folded));
    }
    let isolated = wannier
        .downfold(&Request {
            coulomb: CoulombBox::Isolated,
            ..request(None)
        })
        .unwrap();
    println!("bits H2 chain isolated: {:016x}", hash(&isolated));
}

#[test]
fn float64_downfold_bits_of_the_spinor_chain_and_the_reduced_screening() {
    let (_ctx, spinor) = chain_set([2, 1, 1], "lda-fr", true);
    let folded = spinor.downfold(&request(None)).unwrap();
    println!("bits H2 spinor chain bare: {:016x}", hash(&folded));
    let (_ctx, symmetric) = chain_symmetric([3, 1, 1]);
    let folded = symmetric.downfold(&screened(Screening::Rpa)).unwrap();
    println!("bits H2 symmetric chain rpa: {:016x}", hash(&folded));
}

#[test]
fn float64_downfold_bits_of_the_magnetic_chain() {
    let (_ctx, magnetic) = chain_with([3, 1, 1], Some([1., -1.]));
    let folded = magnetic
        .downfold(&Request {
            num_particles: Some([1, 1]),
            ..screened(Screening::Crpa)
        })
        .unwrap();
    println!("bits H2 magnetic chain crpa: {:016x}", hash(&folded));
}

/// The largest difference of the two problems relative to the largest entry of the float64 one.
fn miss(a: &[mandacaru_math::C64], b: &[mandacaru_math::C64]) -> (f64, f64) {
    let scale = a.iter().fold(0f64, |m, z| m.max(z.norm()));
    let off = a
        .iter()
        .zip(b)
        .fold(0f64, |m, (x, y)| m.max((x - y).norm()));
    (off, scale)
}

/// The float32 downfold of a cell against the float64 one, bare and screened, as the largest
/// difference of each block relative to the largest entry of the float64 one, and the head.
fn follow(narrow: &Wannier, wide: &Wannier, asks: &[(&str, Request)], bound: f64, head: f64) {
    for (name, ask) in asks {
        let (n, w) = (
            narrow.downfold(ask).unwrap().problem,
            wide.downfold(ask).unwrap().problem,
        );
        let mut blocks = vec![(&w.wannier.two_body[0], &n.wannier.two_body[0], "two-body")];
        let (one, low) = (
            w.wannier.one_body[0].iter().copied().collect::<Vec<_>>(),
            n.wannier.one_body[0].iter().copied().collect::<Vec<_>>(),
        );
        blocks.push((&one, &low, "one-body"));
        for (a, b, what) in blocks {
            let (off, scale) = miss(a, b);
            println!("float32 downfold {name}: {what} off by {off:.2e} of {scale:.2e}");
            assert!(
                off <= bound * scale,
                "{name} {what}: {off:.2e} of {scale:.2e}"
            );
        }
        if let (Some(a), Some(b)) = (w.dielectric_head, n.dielectric_head) {
            println!("float32 downfold {name}: head {b:.6} against {a:.6}");
            assert!((a - b).abs() < head, "{name} head {b} against {a}");
        }
    }
}

/// A float32 crystal's downfold, bare, screened and isolated, against the float64 one of the
/// same cell. The screened ones carry the long-wavelength head, which the float32 Fermi level of
/// the insulator (the middle of its gap) keeps on the float64 value.
#[test]
fn the_float32_downfold_follows_the_float64_one() {
    let (_a, narrow) = chain_in_precision([2, 1, 1], "float32", false);
    let (_b, wide) = chain_in_precision([2, 1, 1], "float64", false);
    let isolated = Request {
        coulomb: CoulombBox::Isolated,
        ..request(None)
    };
    follow(
        &narrow,
        &wide,
        &[
            ("bare", request(None)),
            ("rpa", screened(Screening::Rpa)),
            ("crpa", screened(Screening::Crpa)),
            ("isolated", isolated),
        ],
        1e-4,
        1e-4,
    );
}

/// The same on the noncollinear chain of the spin-orbit set.
#[test]
fn the_float32_spinor_downfold_follows_the_float64_one() {
    let (_a, narrow) = chain_in_precision([2, 1, 1], "float32", true);
    let (_b, wide) = chain_in_precision([2, 1, 1], "float64", true);
    follow(
        &narrow,
        &wide,
        &[("spinor bare", request(None))],
        1e-4,
        1e-4,
    );
}
