//! What a rank of a split crystal holds: the matrices of its own k-points only, reserved from its
//! own context. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{group, run_on, Run};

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
