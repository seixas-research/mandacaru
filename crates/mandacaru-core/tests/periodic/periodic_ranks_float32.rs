//! A crystal of the float32 precision on a group of ranks: its SCF runs in float32 arithmetic on
//! every rank (`Crystal<f32>`), and the group ends with the bits of one process doing the same
//! SCF, as the float64 group does (`periodic_ranks_scf`). The cell is the carbon dimer of the
//! other rank tests on four k-points. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{
    differing, group, options, setup_with, shared_items, state_items,
};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Context;

#[test]
fn two_ranks_of_a_float32_crystal_end_with_the_bits_of_one_process() {
    let float32 = |input: &mut mandacaru_periodic::setup::parse::SetupInput| {
        input.precision = "float32".into();
    };
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let whole = setup_with(&ctx, "lda-sr", float32)
        .build_in::<f32>(&ctx)
        .unwrap();
    let reference = whole.solve(&options()).unwrap();
    assert!(
        reference.converged,
        "the one-process float32 SCF did not converge"
    );
    let reference = state_items(&reference);

    let runs = group(2)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let crystal =
                setup_with(rank.context(), "lda-sr", float32).build_on_in::<f32>(ranks)?;
            let state = crystal.solve_on(ranks, &options())?;
            Ok((state.converged(), shared_items(&state)))
        })
        .unwrap();
    for (rank, (converged, items)) in runs.iter().enumerate() {
        assert!(converged, "rank {rank}: the float32 SCF did not converge");
        let different = differing(&format!("rank {rank}"), &reference, items);
        assert!(
            different.is_empty(),
            "a float32 group differs from one process: {different:?}"
        );
    }
    println!(
        "FLOAT32 ranks: 2 ranks equal one process bit for bit on {} lists",
        reference.len()
    );
}
