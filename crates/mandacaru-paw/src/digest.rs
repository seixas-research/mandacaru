//! The SHA-256 content digest of a dataset ([`dataset_content_sha256`], `PawDataset::content_sha256`), the digest a crystal
//! snapshot pins a dataset by. The content digest covers what the record holds for the physics
//! (its payload and tables without the format version and the core states), not the bytes of the
//! file.
use super::invalid;
use mandacaru_math::Result;
use std::path::Path;

/// The content digest of the dataset file at `path` (`PawDataset::content_sha256`), the record
/// read under `ctx`'s budget like any dataset.
pub fn dataset_content_sha256(ctx: &mandacaru_math::Context, path: &Path) -> Result<String> {
    super::record::PawDataset::read(ctx, path)?.content_sha256(ctx)
}

/// The content digest a crystal snapshot's dataset entry pins (its `content_sha256`), `""` when the
/// entry names none (a dataset that was not read from a file: the snapshot loads, and a force or a
/// hybrid sphere that must read the file again refuses it). An entry that still pins the file's
/// bytes (`sha256`, the layout before content digests) is refused with the remedy: such a crystal
/// is saved again. A saved crystal's energy stands regardless: the crystal loader
/// (`periodic::input`) sets the snapshot's description aside on this refusal and raises it only
/// when a force, a stress or a hybrid sphere asks for the files; a new setup request
/// (`periodic::setup::parse_input_json`) is refused outright.
pub fn pinned_content(entry: &serde_json::Value) -> Result<&str> {
    match (entry.get("content_sha256"), entry.get("sha256")) {
        (Some(value), _) => value
            .as_str()
            .ok_or_else(|| invalid("a dataset's content_sha256 must be a string")),
        (None, Some(_)) => Err(invalid(
            "this crystal was saved when snapshots pinned a dataset by the SHA-256 of its file's \
             bytes; datasets are now pinned by their content (content_sha256): build the crystal \
             again from its structure and save it again",
        )),
        (None, None) => Ok(""),
    }
}
