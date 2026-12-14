//! A rank of a split state holds one `p`-th of the register: its slice of the amplitudes, and its
//! scratch in slices too. The context's peak is the measure, the problem is built register-free
//! so that no whole table of determinants sits beside the slices.
use crate::shared_state_support::{group, problem, FREE};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_quantum::shared::SharedProblem;

const M: usize = 8;
const QUBITS: usize = 2 * M;

/// What one rank of `ranks` holds at the peak of an evaluation and a pool screening of three
/// generators: the peak of its context, and its slice's rows. The problem (its Hamiltonian and
/// pool, small beside a register and the same on every rank) is built on a context of its own, so
/// that the rank's context measures what the slices of the run hold and nothing else.
fn peaks(ranks: usize) -> Vec<(usize, usize)> {
    let theta = [0.21, -0.17, 0.09];
    group(ranks)
        .run(|rank| {
            let ctx = rank.context();
            assert_eq!(ctx.memory_peak(), 0);
            let build = Context::new(Some(1), 1 << 30)?;
            let built = problem(&build, M, [1, 1], FREE);
            let shared = SharedProblem::new(&built, Ranks::on(rank))?;
            let picked: Vec<usize> = (0..3).collect();
            let run = shared.evaluate(&picked, &theta)?;
            let gradients = shared.pool_gradients(&run.state, run.centered_hpsi.as_slice())?;
            assert_eq!(gradients.len(), built.pool.len());
            Ok((ctx.memory_peak(), run.state.amplitudes().len()))
        })
        .unwrap()
}

#[test]
fn a_rank_holds_one_pth_of_the_amplitudes() {
    let rows = 1usize << QUBITS;
    for ranks in [1usize, 2, 4, 8] {
        for (_, held) in peaks(ranks) {
            assert_eq!(held, rows / ranks, "{ranks} ranks");
        }
    }
}

#[test]
fn a_ranks_peak_memory_falls_as_one_over_the_rank_count() {
    let slice_bytes = |ranks: usize| 16 * (1usize << QUBITS) / ranks;
    let single = peaks(1)[0].0;
    // The scratch of the run is a fixed number of slices (the state, `(H - I) psi`, the partner
    // buffers, the adjoint pair, a batch of actions), plus the two or three of the packed
    // messages when there is a partner rank: its size in slices does not depend on the rank
    // count, so its size in bytes falls as one over it, and no whole state of the register is
    // held beside the slices.
    let slices_single = single as f64 / slice_bytes(1) as f64;
    println!("one process: {single} bytes above the problem ({slices_single:.1} slices)");
    assert!(slices_single < 30., "{slices_single} slices of scratch");
    for ranks in [2usize, 4, 8] {
        for (extra, _) in &peaks(ranks) {
            let slices = *extra as f64 / slice_bytes(ranks) as f64;
            println!(
                "{ranks} ranks: {extra} bytes above the problem ({slices:.1} slices), {:.2} of the one-process peak",
                *extra as f64 / single as f64
            );
            assert!(
                slices > slices_single - 1. && slices < slices_single + 4.,
                "{ranks} ranks: {slices} slices against {slices_single} in one process"
            );
            assert!(
                (*extra * ranks) as f64 <= 1.25 * single as f64,
                "{ranks} ranks hold {extra} bytes against {single} in one process"
            );
        }
    }
}
