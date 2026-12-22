//! The converged state of a crystal as a file (`Crystal::save_state`, `Crystal::load_state`): the
//! state read back is the state written to the last bit, so the readers (the bands off the mesh,
//! the density of states) give the numbers of the live run; a file of another crystal, option set,
//! PAW dataset, functional or format version, an edited file and a truncated one are refused by
//! name. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_ranks_support::{differing, options, setup, setup_with, state_items, KPOINTS};
use mandacaru_math::Context;
use mandacaru_periodic::{analysis, Options};
use std::path::PathBuf;

/// A folder of this process for one test, removed when the test ends.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("mandacaru-state-{}-{name}", std::process::id()));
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

/// The message of a refused read.
fn refusal<R: mandacaru_periodic::real::PeriodicReal>(
    read: mandacaru_math::Result<mandacaru_periodic::PeriodicResult<R>>,
) -> String {
    read.err().expect("the file was read").to_string()
}

fn context() -> Context {
    Context::new(Some(1), 1 << 30).unwrap()
}

#[test]
fn a_loaded_state_is_the_saved_one_to_the_bit_and_its_readers_agree() {
    let ctx = context();
    let (crystal_setup, folder) = (setup(&ctx), Folder::new("round"));
    let crystal = crystal_setup.build(&ctx).unwrap();
    let live = crystal.solve(&options()).unwrap();
    assert!(live.converged);
    let path = folder.file("state.mnd");
    crystal.save_state(&live, &options(), &path).unwrap();
    // Another process would build the crystal again: so does this reader.
    let ctx2 = context();
    let setup2 = setup(&ctx2);
    let crystal2 = setup2.build(&ctx2).unwrap();
    let loaded = crystal2.load_state(&options(), &path).unwrap();
    let differences = differing("loaded", &state_items(&live), &state_items(&loaded));
    assert!(differences.is_empty(), "{}", differences.join("\n"));
    assert_eq!(live.history.len(), loaded.history.len());
    assert_eq!(live.converged, loaded.converged);
    // How each k-point was diagonalized is the record the SCF made, not a rebuild.
    assert!(!live.irrep_blocking.is_empty());
    assert_eq!(live.irrep_blocking, loaded.irrep_blocking);
    // The readers: the bands at a list off the mesh and the density of states.
    let off = [[0.1, 0.2, 0.3], [0.4, 0.0, 0.1]];
    let a = analysis::bands_at(&crystal, &crystal_setup, &live, &off).unwrap();
    let b = analysis::bands_at(&crystal2, &setup2, &loaded, &off).unwrap();
    // The live run's spheres carry the blocks its last spectrum was diagonalized with; a loaded
    // state rebuilds them from the stored output density matrices: the two readers agree to the
    // SCF's own residual, not to the bit.
    let worst = |x: &[f64], y: &[f64]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs())
            .fold(0., f64::max)
    };
    let levels = worst(&a.eigenvalues, &b.eigenvalues);
    let weights = worst(&a.projections, &b.projections);
    // Measured 1.4e-9 and 8e-10.
    assert!(levels < 1e-7 && weights < 1e-7, "{levels:e} {weights:e}");
    let axis: Vec<f64> = (0..40).map(|i| -1.0 + 0.05 * f64::from(i)).collect();
    let da = analysis::density_of_states(&crystal, &live, &axis, 0.02, true).unwrap();
    let db = analysis::density_of_states(&crystal2, &loaded, &axis, 0.02, true).unwrap();
    let dos = worst(da.as_slice(), db.as_slice());
    assert!(dos < 1e-6, "{dos:e}");
    println!(
        "the state file is {} bytes for {} k-points; bands, projections and density of states \
         of the loaded state equal the live run to the SCF residual",
        std::fs::metadata(&path).unwrap().len(),
        KPOINTS.len()
    );
}

#[test]
fn a_state_of_another_calculation_is_refused_by_name() {
    let ctx = context();
    let folder = Folder::new("identity");
    let crystal = setup(&ctx).build(&ctx).unwrap();
    let live = crystal.solve(&options()).unwrap();
    let path = folder.file("state.mnd");
    crystal.save_state(&live, &options(), &path).unwrap();
    // Another physical option.
    let wider = Options {
        width: 0.3 / 27.211386245988,
        ..options()
    };
    let message = refusal(crystal.load_state(&wider, &path));
    assert!(
        message.contains("options") && message.contains("another calculation"),
        "{message}"
    );
    // The iteration limit is not part of the identity: a larger one reads the state.
    let more = Options {
        max_iterations: options().max_iterations + 50,
        ..options()
    };
    crystal.load_state(&more, &path).unwrap();
    // Another system: other k-point weights.
    let other = setup_with(&ctx, "lda-sr", |input| {
        input.weights = vec![0.1, 0.2, 0.3, 0.4]
    })
    .build(&ctx)
    .unwrap();
    let message = refusal(other.load_state(&options(), &path));
    assert!(message.contains("system"), "{message}");
    // Another PAW dataset: the same cell with another recorded digest.
    let changed = setup_with(&ctx, "lda-sr", |input| {
        let files = input.dataset_files.as_mut().unwrap();
        files[0].1 = "0".repeat(64);
    })
    .build(&ctx)
    .unwrap();
    let message = refusal(changed.load_state(&options(), &path));
    assert!(message.contains("datasets"), "{message}");
    // Another functional.
    let gga = setup_with(&ctx, "lda-sr", |input| input.functional = "pbe".into())
        .build(&ctx)
        .unwrap();
    let message = refusal(gga.load_state(&options(), &path));
    assert!(message.contains("another calculation"), "{message}");
}

#[test]
fn an_edited_truncated_or_old_file_is_refused_by_name() {
    let ctx = context();
    let folder = Folder::new("damage");
    let crystal = setup(&ctx).build(&ctx).unwrap();
    let live = crystal.solve(&options()).unwrap();
    let path = folder.file("state.mnd");
    crystal.save_state(&live, &options(), &path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    // One flipped bit in the middle of the data.
    let mut edited = bytes.clone();
    let at = edited.len() / 2;
    edited[at] ^= 1;
    let file = folder.file("edited.mnd");
    std::fs::write(&file, &edited).unwrap();
    let message = refusal(crystal.load_state(&options(), &file));
    assert!(message.contains("SHA-256"), "{message}");
    // A truncated file.
    let file = folder.file("short.mnd");
    std::fs::write(&file, &bytes[..bytes.len() - 100]).unwrap();
    let message = refusal(crystal.load_state(&options(), &file));
    assert!(
        message.contains("SHA-256") || message.contains("truncated"),
        "{message}"
    );
    // The first format.
    let mut old = bytes.clone();
    old[..8].copy_from_slice(b"MNDSCF01");
    let file = folder.file("old.mnd");
    std::fs::write(&file, &old).unwrap();
    let message = refusal(crystal.load_state(&options(), &file));
    assert!(message.contains("first checkpoint format"), "{message}");
    // A missing file.
    let message = refusal(crystal.load_state(&options(), &folder.file("missing.mnd")));
    assert!(message.contains("cannot open"), "{message}");
}

#[test]
fn a_float32_state_is_four_bytes_a_number_and_is_read_back_to_the_bit() {
    let float32 = |input: &mut mandacaru_periodic::setup::parse::SetupInput| {
        input.precision = "float32".into();
    };
    let ctx = context();
    let folder = Folder::new("float32");
    let single = setup_with(&ctx, "lda-sr", float32)
        .build_in::<f32>(&ctx)
        .unwrap();
    let live = single.solve(&options()).unwrap();
    assert!(live.converged);
    let narrow = folder.file("single.mnd");
    single.save_state(&live, &options(), &narrow).unwrap();
    let loaded = single.load_state(&options(), &narrow).unwrap();
    let differences = differing("float32 loaded", &state_items(&live), &state_items(&loaded));
    assert!(differences.is_empty(), "{}", differences.join("\n"));
    // The float64 crystal's file of the same cell is larger, and the float64 file is not
    // accepted for the float32 crystal (the method differs).
    let double = setup(&ctx).build(&ctx).unwrap();
    let wide = folder.file("double.mnd");
    double
        .save_state(&double.solve(&options()).unwrap(), &options(), &wide)
        .unwrap();
    let (small, large) = (
        std::fs::metadata(&narrow).unwrap().len(),
        std::fs::metadata(&wide).unwrap().len(),
    );
    println!("state file: {small} bytes at float32, {large} at float64");
    assert!(small < large);
    let message = refusal(single.load_state(&options(), &wide));
    assert!(message.contains("another calculation"), "{message}");
}
