//! The converged state of a NAO-AE crystal as a file: the Fock matrices of its last iteration (one
//! per k-point and spin block, real and imaginary parts interleaved, column-major) in one column
//! of a Parquet table (`mandacaru-parquet`), with the identity of the problem it belongs to in the
//! key-value metadata. A later run of the same problem starts its SCF from these matrices and
//! converges in a couple of iterations; the values are of the precision of the solve (a PLAIN
//! float32 or float64 column), never widened, so a round trip is bit-identical.
//!
//! **Reading.** The footer is read first (a few hundred bytes): the file must be of this kind, of
//! this problem's identity, and the rows of its column must be the blocks times their length. Only
//! then is the column read, and `read_table` reserves it from the [`Context`] before allocating it.
//! The caller compares the block length with the matrices of its own solid.
use super::solid::StateBlocks;
use mandacaru_math::{sha256::sha256, Context, Error, Result};
use mandacaru_parquet::{read_metadata, read_table, write_table, Column, Table, WriteOptions};
use std::{collections::BTreeMap, path::Path};

const KIND: &str = "nao-ae-crystal-state";
const COLUMN: &str = "fock";

fn refused(path: &Path, what: &str) -> Error {
    Error::Invalid(format!("state file {}: {what}", path.display()))
}

/// The identity of a problem: the digest of its description (see the driver).
pub fn identity(description: &str) -> String {
    sha256(description.as_bytes())
}

/// Writes the Fock `blocks` (all of one length) atomically, as float32 or float64 numbers as they
/// are.
pub fn save(ctx: &Context, path: &Path, identity: &str, blocks: &StateBlocks) -> Result<()> {
    let count = blocks.len();
    let length = if count == 0 { 0 } else { blocks.block_len(0) };
    if count == 0 || length == 0 || (0..count).any(|b| blocks.block_len(b) != length) {
        return Err(Error::Invalid(
            "a state file holds one or more Fock blocks of one length".into(),
        ));
    }
    let column = match blocks {
        StateBlocks::Empty => unreachable!("an empty state was refused above"),
        StateBlocks::F32(blocks) => {
            let mut values = ctx.allocate::<f32>(count * length)?;
            for (b, block) in blocks.iter().enumerate() {
                values.as_mut_slice()[b * length..(b + 1) * length].copy_from_slice(block);
            }
            Column::Float(values)
        }
        StateBlocks::F64(blocks) => {
            let mut values = ctx.allocate::<f64>(count * length)?;
            for (b, block) in blocks.iter().enumerate() {
                values.as_mut_slice()[b * length..(b + 1) * length].copy_from_slice(block);
            }
            Column::Double(values)
        }
    };
    let metadata = BTreeMap::from([
        ("kind".to_string(), KIND.to_string()),
        ("identity".to_string(), identity.to_string()),
        ("blocks".to_string(), count.to_string()),
        ("length".to_string(), length.to_string()),
    ]);
    let table = Table {
        columns: vec![(COLUMN.to_string(), column)],
        metadata,
    };
    write_table(ctx, path, &table, &WriteOptions::default())
}

/// Reads the Fock blocks of the file, refused unless it is this kind of file of this `identity`.
pub fn load(ctx: &Context, path: &Path, identity: &str) -> Result<StateBlocks> {
    let footer = read_metadata(ctx, path)?;
    let get = |key: &str| footer.metadata.get(key).map(String::as_str);
    if get("kind") != Some(KIND) {
        return Err(refused(path, "it is not the state of a NAO-AE crystal"));
    }
    if get("identity") != Some(identity) {
        return Err(refused(
            path,
            "it belongs to another problem (the geometry, the basis, the functional or the options differ)",
        ));
    }
    let number = |key: &str| {
        get(key)
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| refused(path, "its block counts are damaged"))
    };
    let (blocks, length) = (number("blocks")?, number("length")?);
    if blocks.checked_mul(length) != usize::try_from(footer.num_rows).ok() {
        return Err(refused(
            path,
            "its rows are not the blocks times their length",
        ));
    }
    let table = read_table(ctx, path)?;
    let column = table
        .column(COLUMN)
        .ok_or_else(|| refused(path, "it has no Fock column"))?;
    if let Some(values) = column.as_f32() {
        let _copy = ctx.reserve(values.len() * 4)?;
        return Ok(StateBlocks::F32(
            values.chunks(length).map(<[f32]>::to_vec).collect(),
        ));
    }
    let values = column
        .as_f64()
        .ok_or_else(|| refused(path, "its Fock column is not numbers"))?;
    let _copy = ctx.reserve(values.len() * 8)?;
    Ok(StateBlocks::F64(
        values.chunks(length).map(<[f64]>::to_vec).collect(),
    ))
}
