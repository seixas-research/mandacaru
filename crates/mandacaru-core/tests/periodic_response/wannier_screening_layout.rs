//! The loop over the mesh vectors of a screened downfold on every processor layout. Each vector
//! is one serial polarizability and Dyson solve on a lane of the context, so the downfolded
//! problem (every integral of the fragment, its one-body part and the head) is the same, bit for
//! bit, on one thread, on several and in the smallest memory the run fits in; a budget the lanes
//! cannot fit even one at a time is refused by name (`Error::Budget`). The H2 chain stands for
//! both routes: the full RPA of a crystal that keeps no space group, every vector of a 6 x 1 x 1
//! mesh a task of its own, and the constrained RPA on the stars of the space group on a 1 x 3 x 3
//! mesh. The chain's datasets come from `MANDACARU_PAW_PATH`.
use crate::wannier_downfold_support::{bits, chain_in, request};
use mandacaru_math::{Context, Error};
use mandacaru_periodic::wannier::downfold::{QReduction, Request, Screening};

/// (name, mesh, the crystal keeps its space group, the screening): the full RPA of a crystal
/// without one computes every vector; the constrained RPA of one with it runs on the stars.
const ROUTES: [(&str, [usize; 3], bool, Screening); 2] = [
    ("every mesh vector", [6, 1, 1], false, Screening::Rpa),
    ("space-group stars", [1, 3, 3], true, Screening::Crpa),
];

fn request_with(screening: Screening, cutoff: f64) -> Request {
    Request {
        screening: Some(screening),
        cutoff: Some(cutoff),
        ..request(Some(vec![(0, [0; 3])]))
    }
}

/// The downfold of the chain `size` on `ctx`: its bits, the workers the downfold handed work to
/// (the context counts every task a region gives a worker), and which mesh vectors it computed.
fn downfold(
    ctx: Context,
    size: [usize; 3],
    symmetry: bool,
    screening: Screening,
) -> (Vec<u64>, usize, QReduction) {
    let (ctx, wannier) = chain_in(ctx, size, symmetry);
    let before = ctx.workers_total();
    let folded = wannier.downfold(&request_with(screening, 2.0)).unwrap();
    (
        bits(&folded),
        ctx.workers_total() - before,
        folded.q_reduction.clone().unwrap(),
    )
}

#[test]
fn the_downfold_is_the_same_on_every_layout_and_in_the_smallest_memory() {
    for (route, size, symmetry, screening) in ROUTES {
        let one = Context::new(Some(1), 1 << 30).unwrap();
        let (reference, workers, computed) = downfold(one.clone(), size, symmetry, screening);
        // The interaction, the one-body part of the one function, and the head.
        assert!(reference.len() >= 4);
        assert_eq!(workers, 0, "{route}: one thread has no worker");
        // The route is the one the case names: every mesh vector, or the space group's stars.
        if symmetry {
            assert!(
                computed.operations > 0 && computed.declined.is_none(),
                "{computed:?}"
            );
            assert!(computed.computed < computed.mesh, "{computed:?}");
        } else {
            assert!(computed.declined.is_some(), "{computed:?}");
            assert_eq!(computed.computed, computed.mesh, "{computed:?}");
        }
        eprintln!(
            "{route}: {} numbers, {computed:?}, peak {:.1} MiB at one thread",
            reference.len(),
            one.memory_peak_mib()
        );
        // (name, context, whether the downfold must hand work to workers)
        let layouts = [
            ("4 threads", Context::new(Some(4), 1 << 30).unwrap(), true),
            (
                "4 threads in the memory of one",
                Context::new(Some(4), one.memory_peak() + (1 << 20)).unwrap(),
                false,
            ),
        ];
        for (name, ctx, parallel) in layouts {
            let (other, workers, _) = downfold(ctx, size, symmetry, screening);
            eprintln!("{route} on {name}: {workers} tasks given to workers");
            if parallel {
                assert!(workers > 1, "{route} on {name} used no worker");
            }
            assert_eq!(other, reference, "{route} on {name}");
        }
    }
}

#[test]
fn a_budget_the_lanes_cannot_fit_is_refused_by_name() {
    // The run fits in the one-thread peak plus 1 MiB at the cutoff of the other test; at a cutoff
    // that multiplies the plane waves by more than twenty, the Dyson solve of one vector (a dozen
    // matrices of tens of megabytes) cannot fit, with one lane as with four.
    let one = Context::new(Some(1), 1 << 30).unwrap();
    let (_, wannier) = chain_in(one.clone(), [6, 1, 1], false);
    wannier
        .downfold(&request_with(Screening::Rpa, 2.0))
        .unwrap();
    let limit = one.memory_peak() + (1 << 20);
    for threads in [1, 4] {
        let ctx = Context::new(Some(threads), limit).unwrap();
        let (_, wannier) = chain_in(ctx, [6, 1, 1], false);
        let refused = wannier.downfold(&request_with(Screening::Rpa, 6.0));
        assert!(
            matches!(refused, Err(Error::Budget { .. })),
            "{threads} threads: {:?}",
            refused.map(|_| ())
        );
    }
}
