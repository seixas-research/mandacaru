//! What a rank of a split crystal holds: the matrices of its own k-points only, reserved from its
//! own context, and the k-independent tables, which every k-point reads whole, so every rank holds
//! them whole. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{group, run_cell_on, run_on, setup_on_a_mesh, Run};
use mandacaru_math::Context;
use mandacaru_periodic::setup::PeriodicSetup;

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn line(label: &str, run: &Run) -> String {
    format!(
        "{label} rank {}: held after the build {:.2} MiB; peak after the build {:.2}, after the \
         SCF {:.2}, after the force and the stress {:.2} MiB",
        run.rank,
        mib(run.held_after_build),
        mib(run.peak_after_build),
        mib(run.peak_after_scf),
        mib(run.peak)
    )
}

#[test]
fn a_rank_holds_and_peaks_below_the_one_rank_run_with_its_share_of_the_points() {
    let whole = group(1).run(|rank| run_on(rank, true)).unwrap().remove(0);
    println!("{}", line("1 rank, 4 points:", &whole));
    let runs = group(4).run(|rank| run_on(rank, true)).unwrap();
    for run in &runs {
        println!("{}", line("4 ranks, 1 point each:", run));
        // The crystal a rank builds holds one point of four: fewer bytes than the whole.
        assert!(
            run.held_after_build < whole.held_after_build,
            "rank {} holds {} bytes after the build, the one-rank run {}",
            run.rank,
            run.held_after_build,
            whole.held_after_build
        );
        // And the peak of the whole calculation falls with it.
        assert!(
            run.peak < whole.peak,
            "rank {} peaks at {} bytes, the one-rank run at {}",
            run.rank,
            run.peak,
            whole.peak
        );
        assert!(run.peak_after_scf < whole.peak_after_scf);
    }
}

/// The peak of a rank is the working set of one chunk of a table's quadrature (the same on every
/// rank, whatever the rank count) on top of what the rank holds, and what it holds falls with its
/// share of the points: on 16 points, the 12 points a rank of four does not own are matrices and
/// bands it never forms, a fall several times that of the four-point cell (about 1 MiB there).
#[test]
fn the_peak_of_a_rank_falls_by_the_matrices_of_the_points_it_does_not_own() {
    fn mesh(ctx: &Context) -> PeriodicSetup {
        setup_on_a_mesh(ctx, 16)
    }
    let whole = group(1)
        .run(|rank| run_cell_on(rank, true, mesh))
        .unwrap()
        .remove(0);
    println!("{}", line("1 rank, 16 points:", &whole));
    let runs = group(4).run(|rank| run_cell_on(rank, true, mesh)).unwrap();
    // The four-point cell's fall was 1.03 MiB on every rank (66.02 to 64.99 MiB); here the
    // largest peak of the four ranks falls by 4.09 MiB (70.00 to 65.91 MiB).
    let least_fall = 3 << 20;
    for run in &runs {
        println!("{}", line("4 ranks, 4 points each:", run));
        assert!(
            run.held_after_build + 3 * (whole.held_after_build / 4) / 2 < whole.held_after_build,
            "rank {} holds {} bytes after the build, the one-rank run {}",
            run.rank,
            run.held_after_build,
            whole.held_after_build
        );
        assert!(
            run.peak + least_fall < whole.peak,
            "rank {} peaks at {:.2} MiB, the one-rank run at {:.2} MiB: a fall of less than {} MiB",
            run.rank,
            mib(run.peak),
            mib(whole.peak),
            mib(least_fall)
        );
    }
}
