//! The sphere state of a float32 raw-basis SCF is mixed in the dual projector layout, and a
//! checkpoint records that layout (the section `spl`). A file written before the record holds the
//! raw layout: it is read through the Vanderbilt transform, so an older checkpoint resumes to the
//! same state instead of reading raw blocks as dual ones. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::checkpoint::{write, Reader, Schedule};
use mandacaru_periodic::{Crystal, Options};
use num_complex::Complex;
use std::path::{Path, PathBuf};

const KIND: &str = "crystal-scf";

/// A folder of this process for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("mandacaru-sphere-layout-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn schedule(write: Option<&PathBuf>, resume: Option<&PathBuf>) -> Schedule {
    let text = |p: &PathBuf| p.to_string_lossy().into_owned();
    let (write, resume) = (write.map(text), resume.map(text));
    Schedule::new(
        write.as_deref(),
        write.as_ref().map(|_| 1),
        resume.as_deref(),
    )
    .unwrap()
    .unwrap()
}

/// The flat pairs of the blocks of an older run's sphere state.
fn pairs(blocks: &[Vec<Complex<f64>>]) -> Vec<f64> {
    blocks.iter().flatten().flat_map(|z| [z.re, z.im]).collect()
}

/// The file `from` rewritten as an older run wrote it: no layout record, the sphere state in the
/// raw projector layout (`raw_state`, here the exact one of the float64 raw-basis SCF of the same
/// cell) and an empty mixer history (the sphere tail of an older history is in the raw layout too;
/// the density, the eigenvectors and the iteration record are the ones of `from`). With
/// `keep_record` the raw blocks are given the record of the dual layout instead: the control that
/// reads them as they are.
fn as_written_before(
    crystal: &Crystal<f32>,
    options: &Options,
    from: &Path,
    to: &Path,
    raw_state: &[Vec<Complex<f64>>],
    keep_record: bool,
) {
    let identity = crystal.checkpoint_identity(options);
    let identity: Vec<(&str, &str)> = identity
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let spheres = crystal.sphere_hartree().unwrap().unwrap();
    assert!(
        spheres.is_dual(),
        "the float32 raw-basis crystal is not on the dual route"
    );
    let mut reader = Reader::open(&crystal.context, from, KIND, &identity).unwrap();
    assert!(
        reader.has("spl"),
        "the file does not record its sphere layout"
    );
    let mut sections: Vec<(String, Vec<f64>)> = Vec::new();
    let mut names: Vec<String> = ["step", "rho", "q", "record"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    for index in 0..crystal.spins * crystal.points.len() {
        names.push(format!("y{index}"));
    }
    for name in names {
        sections.push((name.clone(), reader.get(&name).unwrap().to_vec()));
    }
    sections.push(("gram".to_string(), vec![0.]));
    sections.push(("sp".to_string(), pairs(raw_state)));
    if keep_record {
        sections.push(("spl".to_string(), vec![1.]));
    }
    write(to, KIND, &identity, sections.len(), |file| {
        for (name, values) in &sections {
            file.put(name, values)?;
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn an_older_raw_layout_checkpoint_resumes_to_the_state_of_a_new_one() {
    let cell = lih("lda-sr");
    let solved = solve_in_precision_basis_f32(&cell, "raw");
    let crystal = &solved.crystal;
    let options = Options {
        width: cell.width,
        ..Options::default()
    };
    let folder = Folder::new();
    let (new, old) = (folder.file("new.mnd"), folder.file("old.mnd"));
    let written = crystal
        .solve_checkpointed(&options, &schedule(Some(&new), None))
        .unwrap();
    assert!(written.converged);
    let exact = solve_in_precision_basis(&cell, "raw");
    let raw_state = &exact
        .state
        .sphere
        .as_ref()
        .expect("the float64 sphere state")
        .state;
    as_written_before(crystal, &options, &new, &old, raw_state, false);
    // The control: the raw blocks under a record that says they are dual are read as they are.
    let wrong = folder.file("wrong.mnd");
    as_written_before(crystal, &options, &new, &wrong, raw_state, true);

    let energy = f64::from(written.energy);
    let from_new = crystal
        .solve_checkpointed(&options, &schedule(None, Some(&new)))
        .unwrap();
    let from_old = crystal
        .solve_checkpointed(&options, &schedule(None, Some(&old)))
        .unwrap();
    let from_wrong = crystal
        .solve_checkpointed(&options, &schedule(None, Some(&wrong)))
        .unwrap();
    // the energy and the levels of the run that resumes, against the written run's
    let off = |r: &mandacaru_periodic::PeriodicResult<f32>| {
        let levels = r
            .eigenvalues
            .iter()
            .flatten()
            .zip(written.eigenvalues.iter().flatten())
            .fold(0f64, |m, (a, b)| {
                m.max((f64::from(*a) - f64::from(*b)).abs())
            });
        (
            (f64::from(r.energy) - energy).abs(),
            levels,
            r.history.len(),
        )
    };
    let (a, b, c) = (off(&from_new), off(&from_old), off(&from_wrong));
    println!(
        "LiH float32 checkpoint (energy Ha, levels Ha, iterations): resumed from the new layout \
         {a:?}, from the raw one {b:?}, from raw blocks read as dual {c:?}; written run {} iterations",
        written.history.len()
    );
    assert!(from_new.converged && from_old.converged);
    assert!(
        a.0 < 1e-5 && b.0 < 1e-5 && a.1 < 1e-5 && b.1 < 1e-5,
        "{a:?} {b:?}"
    );
    // The converted state is the state of the run: it settles within a few iterations of the
    // written one, while the same blocks read as dual ones need many more.
    let extra = |r: &(f64, f64, usize)| r.2 - written.history.len();
    assert!(
        extra(&b) <= 6,
        "the converted older file took {} more iterations",
        extra(&b)
    );
    assert!(
        extra(&c) >= extra(&b) + 8,
        "the control took {} more iterations",
        extra(&c)
    );
}
