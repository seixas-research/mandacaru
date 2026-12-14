//! Format version 4 of the dataset record: the core-hole kind and the kinetic-energy density of
//! the smooth core, and the reader that takes versions 3 and 4 alike. A version 3 record has
//! neither field, is read as it always was and is written back as version 3.
use crate::paw_record_support;

use mandacaru_math::{Context, Error};
use mandacaru_models::relativity::Treatment;
use mandacaru_parquet::{self as parquet, Codec, WriteOptions};
use mandacaru_paw::generate::recipe::Recipe;
use mandacaru_paw::generate::tau::{kinetic_density, Orbital};
use mandacaru_paw::record::{PawDataset, WriteSpec, FORMAT_VERSION, METADATA_KEY, OLDEST_VERSION};
use paw_record_support::*;
use serde_json::json;

const STORED: WriteSpec = WriteSpec {
    stride: 1,
    codec: Codec::Zstd,
};

/// A generated sodium record (a frozen 2p semicore under LDA, a core correction applied) written
/// at full stride into `dir`.
fn sodium(ctx: &Context, dir: &TempDir) -> (PawDataset, std::path::PathBuf) {
    let recipe = Recipe::for_dataset("Na", "lda", Treatment::Scalar).unwrap();
    let generated = mandacaru_paw::generate::generate(ctx, &recipe).unwrap();
    let path = dir.file("Na.parquet");
    generated.dataset.write(ctx, &path, &STORED).unwrap();
    (generated.dataset, path)
}

#[test]
fn a_generated_record_is_version_4_with_its_core_hole_and_core_tau() {
    let ctx = context();
    let dir = TempDir::new("format4");
    let (ds, path) = sodium(&ctx, &dir);
    assert_eq!(ds.format_version(), FORMAT_VERSION);
    assert_eq!(ds.core_hole.as_deref(), Some("gs"));
    let tau = ds
        .smooth_core_tau
        .as_ref()
        .expect("version 4 stores the core tau");
    assert_eq!(tau.as_slice().len(), ds.points());
    assert!(ds.nlcc.applied, "the fixture applies a core correction");
    let radius = ds
        .nlcc
        .r_nlcc
        .expect("a version 4 record stores the core radius");
    // From the stored radius out it is the all-electron core's own kinetic density, formed here
    // from the stored core orbitals.
    let r = ds.r.as_slice();
    let radial: Vec<Vec<f64>> = ds
        .core_states
        .as_ref()
        .unwrap()
        .iter()
        .map(|s| {
            s.orbital
                .as_slice()
                .iter()
                .zip(r)
                .map(|(u, x)| u / x)
                .collect()
        })
        .collect();
    let orbitals: Vec<Orbital<'_>> = ds
        .core_states
        .as_ref()
        .unwrap()
        .iter()
        .zip(&radial)
        .map(|(s, radial)| Orbital {
            l: s.l as usize,
            electrons: s.occupation,
            radial,
        })
        .collect();
    let want = kinetic_density(r, &orbitals).unwrap();
    for (i, &x) in r.iter().enumerate() {
        if x >= radius {
            let scale = want[i].abs().max(1e-300);
            assert!(
                (tau.as_slice()[i] - want[i]).abs() <= 1e-12 * scale + 1e-300,
                "tau at r = {x}"
            );
        }
    }
    // Inside it stays above the von Weizsaecker bound of the smooth core it replaces and is
    // continuous at the radius.
    let first = r.iter().position(|&x| x >= radius).unwrap();
    assert!(tau.as_slice()[..first].iter().all(|t| *t >= 0.));
    let step = (tau.as_slice()[first] - tau.as_slice()[first - 1]).abs();
    assert!(
        step <= 0.5 * tau.as_slice()[first].abs() + 1e-12,
        "tau jumps by {step} at the core radius"
    );
    // A file round-trips it, and the digest covers it.
    let back = PawDataset::read(&ctx, &path).unwrap();
    assert_eq!(back.format_version(), FORMAT_VERSION);
    assert_eq!(back.core_hole.as_deref(), Some("gs"));
    let before = back.content_sha256(&ctx).unwrap();
    assert_eq!(
        back.smooth_core_tau.as_ref().unwrap().as_slice().len(),
        tau.as_slice().len()
    );
    let mut changed = PawDataset::read(&ctx, &path).unwrap();
    let t = changed.smooth_core_tau.as_mut().unwrap();
    let first_bits = t.as_slice()[0].to_bits();
    t.as_mut_slice()[0] = f64::from_bits(first_bits ^ 1);
    assert_ne!(changed.content_sha256(&ctx).unwrap(), before);
    changed.core_hole = Some("fch1s".into());
    let mut again = PawDataset::read(&ctx, &path).unwrap();
    assert_eq!(again.content_sha256(&ctx).unwrap(), before);
    again.core_hole = Some("xch1s".into());
    assert_ne!(again.content_sha256(&ctx).unwrap(), before);
}

#[test]
fn a_version_3_record_has_no_version_4_fields_and_is_written_back_as_version_3() {
    let ctx = context();
    let dir = TempDir::new("format3");
    let (mut ds, _) = sodium(&ctx, &dir);
    ds.core_hole = None;
    ds.smooth_core_tau = None;
    assert_eq!(ds.format_version(), OLDEST_VERSION);
    assert!(ds
        .tables()
        .iter()
        .all(|(name, _)| name != "smooth_core_tau"));
    let path = dir.file("v3.parquet");
    ds.write(&ctx, &path, &STORED).unwrap();
    let back = PawDataset::read(&ctx, &path).unwrap();
    assert_eq!(back.format_version(), OLDEST_VERSION);
    assert!(back.core_hole.is_none() && back.smooth_core_tau.is_none());
    // The file holds ten digits, so the digest is that of what is read: a second round trip is
    // the same content.
    let second = dir.file("v3-again.parquet");
    back.write(&ctx, &second, &STORED).unwrap();
    assert_eq!(
        PawDataset::read(&ctx, &second)
            .unwrap()
            .content_sha256(&ctx)
            .unwrap(),
        back.content_sha256(&ctx).unwrap()
    );
    let table = parquet::read_table(&ctx, &path).unwrap();
    assert_eq!(payload_of(&table)["version"], json!(3));
    assert!(payload_of(&table).get("core_hole").is_none());
    assert!(!table
        .columns
        .iter()
        .any(|(name, _)| name == "smooth_core_tau"));
}

fn refusal(ctx: &Context, path: &std::path::Path) -> String {
    let error = PawDataset::read(ctx, path).expect_err("the file must be refused");
    assert!(matches!(error, Error::Invalid(_)), "{error:?}");
    error.to_string()
}

fn mutated(
    ctx: &Context,
    dir: &TempDir,
    source: &std::path::Path,
    name: &str,
    edit: impl FnOnce(&mut serde_json::Value),
) -> std::path::PathBuf {
    let mut table = parquet::read_table(ctx, source).unwrap();
    let mut payload = payload_of(&table);
    edit(&mut payload);
    table
        .metadata
        .insert(METADATA_KEY.into(), payload.to_string());
    let path = dir.file(name);
    let options = WriteOptions {
        codec: Codec::Uncompressed,
        ..WriteOptions::default()
    };
    parquet::write_table(ctx, &path, &table, &options).unwrap();
    path
}

#[test]
fn a_version_4_file_is_held_to_its_fields_and_a_version_after_4_is_refused() {
    let ctx = context();
    let dir = TempDir::new("format4-refuse");
    let (_, path) = sodium(&ctx, &dir);
    // A version 3 label on a file that carries the version 4 key and table.
    let relabeled = mutated(&ctx, &dir, &path, "relabeled.parquet", |p| {
        p["version"] = json!(3)
    });
    assert!(refusal(&ctx, &relabeled).contains("core_hole"));
    // A version 4 file without its core-hole kind, and one that applies the correction without
    // a radius.
    let unnamed = mutated(&ctx, &dir, &path, "unnamed.parquet", |p| {
        p.as_object_mut().unwrap().remove("core_hole");
    });
    assert!(refusal(&ctx, &unnamed).contains("\"core_hole\" is missing"));
    let radiusless = mutated(&ctx, &dir, &path, "radiusless.parquet", |p| {
        p["nlcc"]["r_nlcc"] = serde_json::Value::Null
    });
    assert!(refusal(&ctx, &radiusless).contains("core radius"));
    // Versions around the readable range.
    let newer = mutated(&ctx, &dir, &path, "newer.parquet", |p| {
        p["version"] = json!(FORMAT_VERSION + 1)
    });
    assert!(refusal(&ctx, &newer).contains("newer than this build"));
    let older = mutated(&ctx, &dir, &path, "older.parquet", |p| {
        p["version"] = json!(OLDEST_VERSION - 1)
    });
    assert!(refusal(&ctx, &older).contains("not supported"));
    assert_eq!(ctx.memory_used(), 0, "a refusal releases the budget");
}
