//! The distributed algorithms under a real MPI launch.
//!
//! Built with the Cargo feature `mpi` and run under the launcher, one case per launch:
//!
//! ```text
//! mpiexec -n 3 -x MANDACARU_PAW_PATH mpi_parity crystal
//! ```
//!
//! `crystal`, `molecular` and `quantum` run one case on the ranks of the launch. Rank 0 then
//! runs the same case on one process and on the same number of in-process ranks, and checks every
//! rank of the launch against them: the lists of numbers equal bit for bit, and the counted
//! traffic equal. `fail-error`, `fail-panic`, `fail-exit` and `fail-signal` make rank 1 fail on
//! purpose while its peers wait in a collective: the group must end with an error, which the
//! launcher's own `--timeout` bounds.
//!
//! `crystal-write` and `molecular-write` also write the SCF checkpoint to the file named by
//! `MANDACARU_SCF_CHECKPOINT` every second iteration and list its bytes; `crystal-resume` and
//! `molecular-resume` continue from that file, written by a launch of any size, and must end with
//! the lists of the run that was never stopped.
//!
//! `budget COUNT` has rank 1 all-gather `COUNT` numbers on a node of 64 MiB (a third of it a
//! rank at three ranks); `budget-in-process COUNT` is the same on three in-process ranks, with no
//! launcher: both backends must accept and refuse the same sizes, with the same message.
//!
//! Started with no launcher, the program is a group of one (Open MPI's singleton): the cases run
//! on it and are compared with the in-process group of one and with one process.
//!
//! The systems are those of the in-process rank tests; their support modules are included here
//! from the test tree.

// This example must move with those support modules: the paths below name the test tree, and a
// change to a module there (its function signatures, the systems it builds) is a change here.
// The support modules serve many tests; this program uses a part of each (all but the last allow
// unused items themselves).
#[path = "../../tests/molecular/molecular_ranks_support/mod.rs"]
mod molecular_ranks_support;
#[path = "../../tests/periodic/periodic_ranks_support/mod.rs"]
mod periodic_ranks_support;
#[path = "../../tests/common/setup_shells_support/mod.rs"]
mod setup_shells_support;
#[path = "../../tests/common/setup_support/mod.rs"]
mod setup_support;
#[allow(dead_code)]
#[path = "../../tests/quantum/shared_state_support/mod.rs"]
mod shared_state_support;

mod cases;

use cases::{simulated, Case, Item};
use mandacaru_communications::{InProcess, Mpi, MpiRank, Traffic, Transport};
use mandacaru_math::{Error, Result};
use periodic_ranks_support::digest;

/// Numbers a rank's report takes in the gather after two per list (the halves of its digest):
/// the four counters of its traffic and the memory limit of its context.
const TAIL_NUMBERS: usize = 5;

fn digest_of(item: &Item) -> u64 {
    digest(std::slice::from_ref(item))
}

fn encode(items: &[Item], traffic: Traffic, limit: usize) -> Vec<f64> {
    let mut report = Vec::with_capacity(2 * items.len() + TAIL_NUMBERS);
    for item in items {
        let d = digest_of(item);
        report.extend([(d >> 32) as f64, (d & 0xffff_ffff) as f64]);
    }
    report.extend([
        traffic.bytes_sent as f64,
        traffic.bytes_received as f64,
        traffic.messages_sent as f64,
        traffic.messages_received as f64,
        limit as f64,
    ]);
    report
}

fn decode(report: &[f64]) -> (Vec<u64>, Traffic, usize) {
    let lists = report.len() - TAIL_NUMBERS;
    let digests = report[..lists]
        .chunks(2)
        .map(|half| ((half[0] as u64) << 32) | half[1] as u64)
        .collect();
    let t = &report[lists..];
    (
        digests,
        Traffic {
            bytes_sent: t[0] as u64,
            bytes_received: t[1] as u64,
            messages_sent: t[2] as u64,
            messages_received: t[3] as u64,
        },
        t[4] as usize,
    )
}

fn verdict(agree: bool, yes: &'static str, no: &'static str) -> &'static str {
    if agree {
        yes
    } else {
        no
    }
}

/// Rank 0: every rank of the launch against the in-process group of the same size and against
/// one process. Prints one line per rank; returns whether everything agreed.
fn compare(case: Case, items: &[Item], reports: &[Vec<f64>]) -> Result<bool> {
    let ranks = reports.len();
    let simulated = simulated(ranks)?.run(|rank| {
        Ok((
            case.on(rank)?,
            rank.traffic(),
            rank.context().memory_limit(),
        ))
    })?;
    let refused = items.len() == 1 && items[0].0 == "refusal";
    let whole = if refused { Vec::new() } else { case.whole()? };
    let mut agreed = true;
    for (rank, report) in reports.iter().enumerate() {
        let (digests, traffic, limit) = decode(report);
        let (twin, twin_traffic, twin_limit) = &simulated[rank];
        let mut against_simulated = true;
        let mut against_whole = true;
        let mut compared = 0;
        for (k, (name, _)) in items.iter().enumerate() {
            if digests[k] != digest_of(&twin[k]) {
                against_simulated = false;
                println!("  rank {rank}: {name} differs from the in-process group");
            }
            if let Some(reference) = whole.iter().find(|(n, _)| n == name) {
                compared += 1;
                if digests[k] != digest_of(reference) {
                    against_whole = false;
                    println!("  rank {rank}: {name} differs from one process");
                }
            }
        }
        let same_traffic = traffic == *twin_traffic;
        let same_budget = limit == *twin_limit;
        agreed &= against_simulated && against_whole && same_traffic && same_budget;
        println!(
            "{} on {ranks} ranks, rank {rank}: {} lists, in-process {}, one process {} ({compared} \
             compared), traffic {} B sent / {} B received in {} / {} messages, equal to in-process \
             {}, budget {} MiB, equal to in-process {}",
            case.name(),
            digests.len(),
            verdict(against_simulated, "equal", "DIFFERENT"),
            verdict(against_whole, "equal", "DIFFERENT"),
            traffic.bytes_sent,
            traffic.bytes_received,
            traffic.messages_sent,
            traffic.messages_received,
            verdict(same_traffic, "yes", "NO"),
            limit >> 20,
            verdict(same_budget, "yes", "NO"),
        );
        if !same_traffic {
            println!(
                "  in-process: {} B sent / {} B received in {} / {} messages",
                twin_traffic.bytes_sent,
                twin_traffic.bytes_received,
                twin_traffic.messages_sent,
                twin_traffic.messages_received
            );
        }
        if rank == 0 {
            println!(
                "  digest of rank 0's lists {:016x}{}",
                digest(items),
                verdict(refused, " (refused on every rank)", "")
            );
        }
    }
    Ok(agreed)
}

fn parity(rank: &MpiRank, case: Case) -> Result<()> {
    let items = case.on(rank)?;
    // The traffic of the case itself: the gather that follows is not part of it.
    let report = encode(&items, rank.traffic(), rank.context().memory_limit());
    let reports = rank.all_gather(&report)?;
    let mut verdict = [1.0];
    if rank.rank() == 0 {
        verdict[0] = f64::from(u8::from(compare(case, &items, &reports)?));
    }
    rank.broadcast(0, &mut verdict)?;
    if verdict[0] != 1.0 {
        return Err(Error::Invalid(
            "the launch differs from the in-process group or from one process".into(),
        ));
    }
    Ok(())
}

/// Rank 1 fails as asked while every other rank waits for it inside a collective.
fn failure(rank: &MpiRank, mode: &str) -> Result<()> {
    // Every rank is inside the group before anything fails.
    rank.all_gather(&[rank.rank() as f64])?;
    if rank.rank() != 1 {
        rank.all_gather(&[0.0])?;
        return Ok(());
    }
    match mode {
        "fail-error" => Err(Error::Invalid("rank 1 fails on purpose".into())),
        "fail-panic" => panic!("rank 1 panics on purpose"),
        "fail-exit" => std::process::exit(3),
        "fail-signal" => std::process::abort(),
        other => Err(Error::Invalid(format!("no failure named {other}"))),
    }
}

/// The node of the budget modes: 64 MiB, so a third of it (22369621 bytes, 2796202 numbers) a
/// rank at three ranks.
const BUDGET_NODE_BYTES: usize = 64 << 20;

/// Rank 1 gathers `count` numbers, every other rank one: refused when the largest message does
/// not fit the budget of a rank, on whichever backend.
fn budget(group: &dyn Transport, count: usize) -> Result<()> {
    if group.rank() == 1 {
        group.all_gather(&vec![0.0; count])?;
    } else {
        group.all_gather(&[0.0])?;
    }
    if group.rank() == 0 {
        println!(
            "budget {count} numbers: accepted by {} ranks of {} B each",
            group.size(),
            group.context().memory_limit()
        );
    }
    Ok(())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    let count: usize = args.next().and_then(|c| c.parse().ok()).unwrap_or(0);
    let case = Case::parse(&mode);
    if mode == "budget-in-process" {
        let group = InProcess::new(3, BUDGET_NODE_BYTES).and_then(|g| g.with_ranks_per_node(3));
        if let Err(error) = group.and_then(|g| g.run(|rank| budget(rank, count))) {
            println!("budget {count} numbers: refused: {error}");
        }
        return;
    }
    if case.is_none() && mode != "budget" && !mode.starts_with("fail-") {
        eprintln!(
            "usage: mpi_parity crystal|molecular|quantum|crystal-write|crystal-resume|\
             molecular-write|molecular-resume|fail-error|fail-panic|fail-exit|fail-signal|\
             budget COUNT|budget-in-process COUNT"
        );
        std::process::exit(2);
    }
    let node = if mode == "budget" {
        BUDGET_NODE_BYTES
    } else {
        cases::NODE_BYTES
    };
    let outcome = Mpi::new(node).run(|rank| match case {
        Some(case) => parity(rank, case),
        None if mode == "budget" => budget(rank, count),
        None => failure(rank, &mode),
    });
    if let Err(error) = outcome {
        eprintln!("mpi_parity: {error}");
        std::process::exit(2);
    }
}
