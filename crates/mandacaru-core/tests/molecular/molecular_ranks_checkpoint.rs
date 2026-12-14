//! The checkpoint of a Hartree-Fock SCF: a run that writes a checkpoint every few steps leaves
//! the file a killed run would leave, and a run that resumes from it ends with the bits of the run
//! that was never stopped (energy, levels, density, orbitals and the iteration history), whatever
//! the rank count that wrote the file and the one that reads it. A resume reads the file (a
//! perturbed density changes the state), and a checkpoint of another system, method or
//! option set, a generalized determinant and a symmetrized SCF are refused by name.
use crate::molecular_ranks_support::{bits, chain, digest, group, numbers, scf};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::checkpoint::Schedule;
use mandacaru_math::Context;
use mandacaru_molecular::ScfOptions;
use std::path::PathBuf;

/// A folder of this process for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru-molecular-checkpoint-{}-{name}",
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

/// The numbers of the state of every rank of a group of `ranks` for a chain of `atoms` hydrogen
/// atoms.
fn solved(
    ranks: usize,
    atoms: usize,
    method: &str,
    particles: [usize; 2],
    options: &ScfOptions,
    schedule: &Schedule,
) -> mandacaru_math::Result<Vec<Vec<f64>>> {
    group(ranks).run(|rank| {
        let integrals = chain(rank.context(), atoms, 2);
        let shared = integrals.cholesky_on(Ranks::on(rank))?;
        let state = integrals.mean_field_checkpointed_on(
            &shared,
            Ranks::on(rank),
            method,
            particles,
            options,
            schedule,
        )?;
        Ok(numbers(&state))
    })
}

/// The state of one process that was never stopped.
fn uninterrupted(atoms: usize, method: &str, particles: [usize; 2]) -> Vec<f64> {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let state = chain(&ctx, atoms, 2)
        .mean_field(method, particles, &scf())
        .unwrap();
    numbers(&state)
}

/// The first byte of the numbers of the section `name` of a checkpoint file (the section is
/// announced by the length of its name, the name, its type and the count of its numbers).
fn numbers_of(bytes: &[u8], name: &str) -> usize {
    let mut tag = (name.len() as u64).to_le_bytes().to_vec();
    tag.extend_from_slice(name.as_bytes());
    let at = bytes
        .windows(tag.len())
        .position(|window| window == tag.as_slice())
        .unwrap_or_else(|| panic!("the file has no section {name}"));
    at + tag.len() + 16
}

/// Seals `bytes` again after an edit: the file ends in the SHA-256 of everything before it, which
/// a reader checks first, so an edit that is meant to reach the loop (not the checksum) is sealed.
fn sealed(mut bytes: Vec<u8>) -> Vec<u8> {
    let body = bytes.len() - 64;
    let digest = mandacaru_math::sha256::sha256(&bytes[..body]);
    bytes[body..].copy_from_slice(digest.as_bytes());
    bytes
}

/// The step a checkpoint file holds.
fn step_of(path: &str) -> usize {
    let bytes = std::fs::read(path).unwrap();
    let at = numbers_of(&bytes, "step");
    f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize
}

fn require_equal(label: &str, expected: &[f64], runs: &[Vec<f64>]) {
    for (rank, state) in runs.iter().enumerate() {
        assert_eq!(bits(state), bits(expected), "{label}, rank {rank}");
    }
}

/// A run on `written` ranks that writes every second step, then a run on `resumed` ranks that
/// continues from the last file: both end with the bits of the single process's run.
fn written_on_and_resumed_on(
    atoms: usize,
    method: &str,
    particles: [usize; 2],
    written: usize,
    resumed: usize,
) {
    let expected = uninterrupted(atoms, method, particles);
    let folder = Folder::new(&format!("{method}-{written}-{resumed}"));
    let path = folder.file("scf.mnd");
    let first = solved(
        written,
        atoms,
        method,
        particles,
        &scf(),
        &writing(&path, 2),
    )
    .unwrap();
    require_equal(&format!("{written} ranks writing"), &expected, &first);
    let step = step_of(&path);
    assert!(step >= 2, "the file holds step {step}");
    let second = solved(resumed, atoms, method, particles, &scf(), &resuming(&path)).unwrap();
    require_equal(
        &format!("{method} written on {written}, resumed on {resumed} ranks"),
        &expected,
        &second,
    );
    println!(
        "{method} H{atoms}: written on {written} ranks at step {step}, resumed on {resumed}: the \
         state of the uninterrupted run, digest {:016x}",
        digest(&expected)
    );
}

#[test]
fn a_restricted_checkpoint_of_one_rank_resumes_on_four_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(4, "rhf", [2, 2], 1, 4);
}

#[test]
fn a_restricted_checkpoint_of_four_ranks_resumes_on_one_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(4, "rhf", [2, 2], 4, 1);
}

#[test]
fn a_restricted_checkpoint_of_three_ranks_resumes_on_two_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(4, "rhf", [2, 2], 3, 2);
}

#[test]
fn an_unrestricted_checkpoint_of_two_ranks_resumes_on_one_with_the_bits_of_the_uninterrupted_run() {
    written_on_and_resumed_on(3, "uhf", [2, 1], 2, 1);
}

#[test]
fn the_file_is_the_same_bytes_at_every_rank_count() {
    let folder = Folder::new("bytes");
    let (one, four) = (folder.file("one.mnd"), folder.file("four.mnd"));
    solved(1, 4, "rhf", [2, 2], &scf(), &writing(&one, 3)).unwrap();
    solved(4, 4, "rhf", [2, 2], &scf(), &writing(&four, 3)).unwrap();
    let (one, four) = (std::fs::read(one).unwrap(), std::fs::read(four).unwrap());
    println!(
        "the checkpoint is {} bytes at one rank and at four",
        one.len()
    );
    assert!(
        one == four,
        "the file written on four ranks differs from the one of a single rank"
    );
}

#[test]
fn a_resume_reads_the_file_so_that_a_perturbed_density_changes_the_state() {
    // One start, so that the run the file holds the loop of is the run whose state is returned
    // (with several starts the lowest of them is kept, and a changed loop of another start
    // would leave the result as it was).
    let options = ScfOptions {
        guesses: 1,
        ..scf()
    };
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let expected = numbers(
        &chain(&ctx, 4, 2)
            .mean_field("rhf", [2, 2], &options)
            .unwrap(),
    );
    let folder = Folder::new("perturbed");
    let path = folder.file("scf.mnd");
    solved(1, 4, "rhf", [2, 2], &options, &writing(&path, 2)).unwrap();
    // The loop section opens with the count of density matrices and the rows and columns of the
    // first; the number after them is its first element.
    let mut bytes = std::fs::read(&path).unwrap();
    let at = numbers_of(&bytes, "loop") + 3 * 8;
    let moved = f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) + 1e-3;
    bytes[at..at + 8].copy_from_slice(&moved.to_le_bytes());
    std::fs::write(&path, sealed(bytes)).unwrap();
    let runs = solved(1, 4, "rhf", [2, 2], &options, &resuming(&path)).unwrap();
    assert_ne!(
        bits(&runs[0]),
        bits(&expected),
        "a resume from a changed file repeated the uninterrupted bits: it did not read the file"
    );
}

#[test]
fn a_checkpoint_of_another_system_method_or_option_set_is_refused_by_name() {
    let folder = Folder::new("refused");
    let path = folder.file("scf.mnd");
    solved(1, 4, "rhf", [2, 2], &scf(), &writing(&path, 2)).unwrap();
    let refused = |atoms, method, particles, options: &ScfOptions| {
        solved(1, atoms, method, particles, options, &resuming(&path))
            .unwrap_err()
            .to_string()
    };
    let other = ScfOptions {
        tolerance: 1e-9,
        ..scf()
    };
    let message = refused(4, "rhf", [2, 2], &other);
    assert!(
        message.contains("options") && message.contains("another calculation"),
        "{message}"
    );
    let message = refused(3, "rhf", [2, 2], &scf());
    assert!(message.contains("system"), "{message}");
    let message = refused(4, "uhf", [2, 2], &scf());
    assert!(message.contains("method"), "{message}");
}

#[test]
fn a_generalized_or_symmetrized_scf_is_refused_by_name_when_a_checkpoint_is_asked() {
    let folder = Folder::new("unsupported");
    let schedule = writing(&folder.file("scf.mnd"), 2);
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let integrals = chain(&ctx, 4, 2);
    let message = integrals
        .mean_field_checkpointed("ghf", [2, 2], &scf(), &schedule)
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("not checkpointed"), "{message}");
    let symmetrized = ScfOptions {
        symmetrize: true,
        ..scf()
    };
    let message = integrals
        .mean_field_checkpointed("rhf", [2, 2], &symmetrized, &schedule)
        .err()
        .unwrap()
        .to_string();
    assert!(message.contains("not checkpointed"), "{message}");
}

#[test]
fn a_run_that_stopped_at_its_limit_resumes_with_a_larger_one_to_the_same_bits() {
    let expected = uninterrupted(4, "rhf", [2, 2]);
    let folder = Folder::new("limit");
    let path = folder.file("scf.mnd");
    solved(1, 4, "rhf", [2, 2], &scf(), &writing(&path, 2)).unwrap();
    // The limit steers when a run stops, not which state it reaches: it is not in the file's
    // identity, so a larger one resumes.
    let larger = ScfOptions {
        max_iterations: scf().max_iterations + 100,
        ..scf()
    };
    let runs = solved(1, 4, "rhf", [2, 2], &larger, &resuming(&path)).unwrap();
    require_equal("a larger iteration limit", &expected, &runs);
}

/// The file `bytes` of the current format rewritten as the first format wrote it (see the
/// periodic test of the same name): no version, no section type, no manifest, no trailer.
fn as_first_format(bytes: &[u8], identity: &[(String, String)]) -> Vec<u8> {
    let number = |at: &mut usize| {
        let value = u64::from_le_bytes(bytes[*at..*at + 8].try_into().unwrap());
        *at += 8;
        value as usize
    };
    let text = |at: &mut usize| {
        let length = number(at);
        let text = String::from_utf8(bytes[*at..*at + length].to_vec()).unwrap();
        *at += length;
        text
    };
    let put_text = |out: &mut Vec<u8>, text: &str| {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    };
    let mut at = 16;
    let kind = text(&mut at);
    let pairs = number(&mut at);
    let mut width = 8;
    for _ in 0..pairs {
        let key = text(&mut at);
        if text(&mut at) == "float32" && key == "precision" {
            width = 4;
        }
    }
    let sections = number(&mut at);
    let mut out = b"MNDSCF01".to_vec();
    put_text(&mut out, &kind);
    out.extend_from_slice(&(identity.len() as u64).to_le_bytes());
    for (key, value) in identity {
        put_text(&mut out, key);
        put_text(&mut out, value);
    }
    out.extend_from_slice(&(sections as u64).to_le_bytes());
    for _ in 0..sections {
        let name = text(&mut at);
        let _type = number(&mut at);
        let count = number(&mut at);
        put_text(&mut out, &name);
        out.extend_from_slice(&(count as u64).to_le_bytes());
        out.extend_from_slice(&bytes[at..at + width * count]);
        at += width * count;
    }
    out
}

#[test]
fn a_checkpoint_of_the_first_format_resumes_as_it_always_did() {
    let atoms = 4;
    let expected = uninterrupted(atoms, "rhf", [2, 2]);
    let folder = Folder::new("first");
    let path = folder.file("scf.mnd");
    solved(1, atoms, "rhf", [2, 2], &scf(), &writing(&path, 2)).unwrap();
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let identity = chain(&ctx, atoms, 2)
        .first_format_checkpoint_identity("rhf", [2, 2], &scf())
        .unwrap();
    let old = folder.file("old.mnd");
    std::fs::write(
        &old,
        as_first_format(&std::fs::read(&path).unwrap(), &identity),
    )
    .unwrap();
    assert!(std::fs::read(&old).unwrap().starts_with(b"MNDSCF01"));
    // No trailer to check: the file loads and the run ends with the bits of the uninterrupted one.
    let runs = solved(1, atoms, "rhf", [2, 2], &scf(), &resuming(&old)).unwrap();
    require_equal("a checkpoint of the first format", &expected, &runs);
}
