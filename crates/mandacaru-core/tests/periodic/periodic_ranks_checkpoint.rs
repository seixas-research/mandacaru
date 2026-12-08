//! The checkpoint of a crystal's SCF: a run that writes a checkpoint every few iterations leaves
//! the file a killed run would leave, and a run that resumes from it ends with the bits of the
//! run that was never stopped, whatever the rank count that wrote the file and the one that reads
//! it. The file is the same bytes at every rank count, a resume reads it (a perturbed density
//! changes the history), and a checkpoint of another system or option set, a missing file and a
//! truncated one are refused by name. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{
    differing, digest, group, options, reference, setup, setup_with, shared_items, Item,
};
use mandacaru_math::checkpoint::Schedule;
use mandacaru_models::hubbard_request::Request;
use mandacaru_periodic::Options;
use mandacaru_transport::{Ranks, Transport};
use std::path::PathBuf;

/// A folder of this process for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru-checkpoint-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn writing(path: &str, every: usize) -> Schedule {
    Schedule::new(Some(path), Some(every), None)
        .unwrap()
        .unwrap()
}

fn resuming(path: &str) -> Schedule {
    Schedule::new(None, None, Some(path)).unwrap().unwrap()
}

/// The cell solved on a group of `ranks` with `options` under `schedule`: the state every rank
/// reports.
fn solved(
    ranks: usize,
    options: &Options,
    schedule: &Schedule,
) -> mandacaru_math::Result<Vec<Vec<Item>>> {
    group(ranks).run(|rank| {
        let ranks = Ranks::on(rank);
        let crystal = setup(rank.context()).build_on(ranks)?;
        let state = crystal.solve_checkpointed_on(ranks, options, schedule)?;
        assert!(state.converged(), "the SCF did not converge");
        Ok(shared_items(&state))
    })
}

/// The first byte of the numbers of the section `name` of a checkpoint file (the section is
/// announced by the length of its name, the name and the count of its numbers).
fn numbers_of(bytes: &[u8], name: &str) -> usize {
    let mut tag = (name.len() as u64).to_le_bytes().to_vec();
    tag.extend_from_slice(name.as_bytes());
    let at = bytes
        .windows(tag.len())
        .position(|window| window == tag.as_slice())
        .unwrap_or_else(|| panic!("the file has no section {name}"));
    at + tag.len() + 8
}

fn number_at(bytes: &[u8], at: usize) -> f64 {
    f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// The iteration a checkpoint file holds.
fn step_of(path: &str) -> usize {
    let bytes = std::fs::read(path).unwrap();
    number_at(&bytes, numbers_of(&bytes, "step")) as usize
}

fn require_equal(label: &str, expected: &[Item], runs: &[Vec<Item>]) {
    for (rank, items) in runs.iter().enumerate() {
        let differences = differing(&format!("{label}, rank {rank}"), expected, items);
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }
}

/// A run on `written` ranks that writes every second iteration, then a run on `resumed` ranks
/// that continues from the last file: both end with the bits of the one-process run that was
/// never stopped.
fn written_on_and_resumed_on(written: usize, resumed: usize) {
    let (expected, _) = reference();
    let folder = Folder::new(&format!("{written}-{resumed}"));
    let path = folder.file("scf.mnd");
    let first = solved(written, &options(), &writing(&path, 2)).unwrap();
    require_equal(&format!("{written} ranks writing"), expected, &first);
    let step = step_of(&path);
    let iterations = expected[4].1.len();
    assert!(
        (2..iterations).contains(&step),
        "the file holds iteration {step} of a run of {iterations}"
    );
    let second = solved(resumed, &options(), &resuming(&path)).unwrap();
    require_equal(
        &format!("written on {written}, resumed on {resumed} ranks"),
        expected,
        &second,
    );
    println!(
        "written on {written} ranks after iteration {step} of {iterations}, resumed on {resumed}: \
         the state of the uninterrupted run, digest {:016x}",
        digest(expected)
    );
}

#[test]
fn a_checkpoint_of_one_rank_resumes_on_four_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(1, 4);
}

#[test]
fn a_checkpoint_of_four_ranks_resumes_on_one_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(4, 1);
}

#[test]
fn a_checkpoint_of_two_ranks_resumes_on_two_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(2, 2);
}

#[test]
fn a_checkpoint_of_three_ranks_resumes_on_two_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(3, 2);
}

#[test]
fn the_file_is_the_same_bytes_at_every_rank_count() {
    let folder = Folder::new("bytes");
    let (one, three) = (folder.file("one.mnd"), folder.file("three.mnd"));
    solved(1, &options(), &writing(&one, 3)).unwrap();
    solved(3, &options(), &writing(&three, 3)).unwrap();
    let (one, three) = (std::fs::read(one).unwrap(), std::fs::read(three).unwrap());
    println!(
        "the checkpoint is {} bytes at one rank and at three",
        one.len()
    );
    assert!(
        one == three,
        "the file written on three ranks differs from the one of a single rank"
    );
}

#[test]
fn a_resume_reads_the_file_so_that_a_perturbed_density_changes_the_history() {
    let (expected, _) = reference();
    let folder = Folder::new("perturbed");
    let path = folder.file("scf.mnd");
    solved(1, &options(), &writing(&path, 2)).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let at = numbers_of(&bytes, "rho");
    let moved = number_at(&bytes, at) + 1e-3;
    bytes[at..at + 8].copy_from_slice(&moved.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let runs = solved(1, &options(), &resuming(&path)).unwrap();
    let differences = differing("perturbed", expected, &runs[0]);
    assert!(
        differences.iter().any(|d| d.contains("iterations")),
        "a resume that reads a density 1e-3 away from the saved one must not repeat the saved \
         history: {differences:?}"
    );
}

#[test]
fn a_checkpoint_of_another_system_option_set_or_file_is_refused_by_name() {
    let folder = Folder::new("refused");
    let path = folder.file("scf.mnd");
    solved(1, &options(), &writing(&path, 2)).unwrap();
    // Another option set.
    let other = Options {
        mixing: 0.2,
        ..options()
    };
    let message = solved(1, &other, &resuming(&path)).unwrap_err().to_string();
    assert!(message.contains("options"), "{message}");
    assert!(message.contains("another calculation"), "{message}");
    // Another system: the same atoms on other k-point weights.
    let message = group(1)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let crystal = setup_with(rank.context(), "lda-sr", |input| {
                input.weights = vec![0.1, 0.2, 0.3, 0.4];
            })
            .build_on(ranks)?;
            crystal
                .solve_checkpointed_on(ranks, &options(), &resuming(&path))
                .map(|_| ())
        })
        .unwrap_err()
        .to_string();
    assert!(message.contains("system"), "{message}");
    // A file that is not there, and one cut short.
    let message = solved(1, &options(), &resuming(&folder.file("none.mnd")))
        .unwrap_err()
        .to_string();
    assert!(message.contains("cannot open"), "{message}");
    let bytes = std::fs::read(&path).unwrap();
    let cut = folder.file("cut.mnd");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    assert!(solved(1, &options(), &resuming(&cut)).is_err());
}

#[test]
fn a_dft_plus_u_crystal_is_refused_by_name_when_a_checkpoint_is_asked() {
    let folder = Folder::new("hubbard");
    let schedule = writing(&folder.file("scf.mnd"), 2);
    let message = group(1)
        .run(|rank| {
            let ranks = Ranks::on(rank);
            let crystal = setup_with(rank.context(), "lda-sr", |input| {
                input.hubbard_u = Some(Request::parse(r#"{"C": {"l": "p", "U": 1.0}}"#).unwrap());
            })
            .build_on(ranks)?;
            crystal
                .solve_checkpointed_on(ranks, &options(), &schedule)
                .map(|_| ())
        })
        .unwrap_err()
        .to_string();
    assert!(message.starts_with("DFT+U"), "{message}");
    assert!(message.contains("not checkpointed"), "{message}");
}
