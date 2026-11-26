//! Hamiltonian document to Parquet table glue.
//!
//! A qubit-Hamiltonian document is a JSON-shaped payload; its Parquet form is
//! a three-column table (`pauli`, `real`, `imag`, rows sorted by label) plus
//! seven key-value entries in the footer:
//!
//! | key                             | value                                  |
//! |---------------------------------|----------------------------------------|
//! | `mandacaru.format`              | `mandacaru-qubit-hamiltonian`          |
//! | `mandacaru.version`             | `1`, or `2` for a spinor model         |
//! | `mandacaru.num_qubits`          | the register width, as text            |
//! | `mandacaru.mapping`             | mapping name (default `jordan_wigner`) |
//! | `mandacaru.num_particles`       | compact JSON, `null` or `[alpha,beta]` |
//! | `mandacaru.n_spatial_orbitals`  | compact JSON, `null` or an integer     |
//! | `mandacaru.metadata`            | compact JSON object (default `{}`)     |
//!
//! The two conversions here only move data between the table and the payload.
//! Every rule about what a Hamiltonian may contain (tag, version, qubit limit,
//! energy unit, mapping, particle consistency, finite coefficients, Pauli
//! letters and lengths) stays in `Document::validate`, which runs on the
//! rebuilt payload exactly as it does for a JSON document.
//!
//! Memory: the payload built from a table is reserved from the `Context`
//! before it is built, and the reservation travels with the `Document`.

use crate::{persistence::integer, persistence::HAMILTONIAN, persistence::MAX_FILE_QUBITS};
use mandacaru_math::{product, Context, Error, Reservation, Result};
use mandacaru_parquet::{Column, ColumnKind, Footer, Table, Utf8Column};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Footer key naming the document kind.
pub const KEY_FORMAT: &str = "mandacaru.format";
/// Footer key of the schema version.
pub const KEY_VERSION: &str = "mandacaru.version";
/// Footer key of the register width.
pub const KEY_NUM_QUBITS: &str = "mandacaru.num_qubits";
/// Footer key of the fermion-to-qubit mapping name.
pub const KEY_MAPPING: &str = "mandacaru.mapping";
/// Footer key of the particle counts (JSON).
pub const KEY_NUM_PARTICLES: &str = "mandacaru.num_particles";
/// Footer key of the spatial orbital count (JSON).
pub const KEY_N_SPATIAL_ORBITALS: &str = "mandacaru.n_spatial_orbitals";
/// Footer key of the free-form metadata object (JSON).
pub const KEY_METADATA: &str = "mandacaru.metadata";
/// Column holding the Pauli labels.
pub const COLUMN_PAULI: &str = "pauli";
/// Column holding the real parts.
pub const COLUMN_REAL: &str = "real";
/// Column holding the imaginary parts.
pub const COLUMN_IMAG: &str = "imag";

/// The newest schema version this build reads. A file is written at the oldest version that holds
/// it: 2 only when it records a spinor model (`metadata.spinor`), else 1.
const VERSION: u64 = crate::persistence::HAMILTONIAN_VERSION as u64;
/// Bytes charged per term for the JSON payload: one outer array element, the
/// inner three-element array, the label's `String` header and allocator slack.
const TERM_OVERHEAD: usize = 192;
/// Bytes charged per footer byte for the parsed JSON values of the metadata.
const KV_FACTOR: usize = 32;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// A Python-list style rendering of `names`, for error messages.
fn listing(names: &[&str]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| format!("'{n}'")).collect();
    format!("[{}]", quoted.join(", "))
}

fn key_value<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
    table.metadata.get(key).map(String::as_str)
}

fn json_key(source: &str, key: &str, text: &str) -> Result<Value> {
    serde_json::from_str(text)
        .map_err(|e| invalid(format!("{source} has an unreadable {key} entry: {e}")))
}

/// Longest text of a particle-count or orbital-count entry. The legitimate
/// forms are `null`, an integer and `[a,b]`.
const SMALL_ENTRY_BYTES: usize = 256;

/// `json_key` for an entry that holds a count or a pair of counts.
fn small_json_key(source: &str, key: &str, text: &str) -> Result<Value> {
    if text.len() > SMALL_ENTRY_BYTES {
        return Err(invalid(format!(
            "{source} has an unreadable {key} entry: {} bytes where at most {SMALL_ENTRY_BYTES} are allowed",
            text.len()
        )));
    }
    json_key(source, key, text)
}

fn unsigned_key(source: &str, key: &str, text: Option<&str>) -> Result<u64> {
    let text = text.ok_or_else(|| invalid(format!("{source} lacks the {key} entry")))?;
    text.trim().parse::<u64>().map_err(|_| {
        invalid(format!(
            "{source} has a {key} entry that is not a nonnegative integer: {text:?}"
        ))
    })
}

/// Builds the Hamiltonian payload of `table`, reserving its memory first.
///
/// `source` names the file in messages (already quoted, for example
/// `'/path/h.parquet'`). Reads the footer entries and the three columns only;
/// no Hamiltonian rule is checked here except those needed to read the table
/// at all (the kind, the version ceiling, the entries and columns present with
/// the right types, finite coefficients that JSON can carry). The caller runs
/// `Document::validate` on the result.
pub(crate) fn payload_from_table(
    ctx: &Context,
    table: &Table,
    kind: &str,
    source: &str,
) -> Result<(Value, Reservation)> {
    if kind != HAMILTONIAN {
        return Err(invalid(format!(
            "{source} is a Parquet file; only a qubit Hamiltonian is stored as Parquet, not a {kind} snapshot"
        )));
    }
    if key_value(table, KEY_FORMAT) != Some(HAMILTONIAN) {
        return Err(invalid(format!(
            "{source} is not a Mandacaru qubit-Hamiltonian Parquet file (expected {KEY_FORMAT} = '{HAMILTONIAN}')"
        )));
    }
    let version = unsigned_key(source, KEY_VERSION, key_value(table, KEY_VERSION))?;
    if version > VERSION {
        return Err(invalid(format!(
            "{source} uses Hamiltonian format version {version}, but this build understands up to {VERSION}"
        )));
    }
    let num_qubits = unsigned_key(source, KEY_NUM_QUBITS, key_value(table, KEY_NUM_QUBITS))?;
    let mapping = key_value(table, KEY_MAPPING).unwrap_or("jordan_wigner");

    let found = table.column_names();
    let mut sorted = found.clone();
    sorted.sort_unstable();
    let require = |name: &str| {
        table.column(name).ok_or_else(|| {
            invalid(format!(
                "{source} is missing the '{name}' column (found {})",
                listing(&sorted)
            ))
        })
    };
    let (pauli, real, imag) = (
        require(COLUMN_PAULI)?,
        require(COLUMN_REAL)?,
        require(COLUMN_IMAG)?,
    );
    let labels = pauli.as_utf8().ok_or_else(|| {
        invalid(format!(
            "{source}: the '{COLUMN_PAULI}' column must hold UTF-8 text"
        ))
    })?;
    let real = real.as_f64().ok_or_else(|| {
        invalid(format!(
            "{source}: the '{COLUMN_REAL}' column must hold float64 values"
        ))
    })?;
    let imag = imag.as_f64().ok_or_else(|| {
        invalid(format!(
            "{source}: the '{COLUMN_IMAG}' column must hold float64 values"
        ))
    })?;
    let rows = labels.len();
    if real.len() != rows || imag.len() != rows {
        return Err(invalid(format!(
            "{source}: the '{COLUMN_PAULI}', '{COLUMN_REAL}' and '{COLUMN_IMAG}' columns differ in length"
        )));
    }

    let metadata_bytes: usize = table
        .metadata
        .values()
        .map(String::len)
        .try_fold(0usize, usize::checked_add)
        .ok_or(Error::Overflow)?;
    let per_term = TERM_OVERHEAD
        .checked_add(
            usize::try_from(num_qubits)
                .map_err(|_| Error::Overflow)?
                .min(MAX_FILE_QUBITS + 1),
        )
        .ok_or(Error::Overflow)?;
    let memory = ctx.reserve(
        product(&[rows, per_term])?
            .checked_add(product(&[metadata_bytes, KV_FACTOR])?)
            .ok_or(Error::Overflow)?,
    )?;

    // The memory is reserved above, before any footer entry is parsed into a
    // JSON tree (a value such as `[0,0,0,...]` expands about 16-fold).
    let num_particles = match key_value(table, KEY_NUM_PARTICLES) {
        Some(text) => small_json_key(source, KEY_NUM_PARTICLES, text)?,
        None => Value::Null,
    };
    let n_spatial_orbitals = match key_value(table, KEY_N_SPATIAL_ORBITALS) {
        Some(text) => small_json_key(source, KEY_N_SPATIAL_ORBITALS, text)?,
        None => Value::Null,
    };
    let metadata = match key_value(table, KEY_METADATA) {
        Some(text) => json_key(source, KEY_METADATA, text)?,
        None => json!({}),
    };
    let mut terms = Vec::new();
    terms
        .try_reserve_exact(rows)
        .map_err(|_| Error::Allocation)?;
    for i in 0..rows {
        // A non-finite double has no JSON form; refuse it here with the row
        // instead of letting it become `null` and fail later without context.
        if !real[i].is_finite() || !imag[i].is_finite() {
            return Err(invalid(format!(
                "{source}: row {i} has a non-finite coefficient"
            )));
        }
        terms.push(json!([labels.get(i), real[i], imag[i]]));
    }
    let mut payload = Map::new();
    payload.insert("format".into(), json!(HAMILTONIAN));
    payload.insert("version".into(), json!(version));
    payload.insert("num_qubits".into(), json!(num_qubits));
    payload.insert("mapping".into(), json!(mapping));
    payload.insert("num_particles".into(), num_particles);
    payload.insert("n_spatial_orbitals".into(), n_spatial_orbitals);
    payload.insert("metadata".into(), metadata);
    payload.insert("terms".into(), Value::Array(terms));
    Ok((Value::Object(payload), memory))
}

/// Builds the Hamiltonian payload from a Parquet `footer`, reserving memory first.
///
/// `source` names the file in messages. Verifies footer format, version, qubit count,
/// mapping and column types without reading any data pages.
pub(crate) fn header_from_footer(
    ctx: &Context,
    footer: &Footer,
    kind: &str,
    source: &str,
) -> Result<(Value, Reservation)> {
    if kind != HAMILTONIAN {
        return Err(invalid(format!(
            "{source} is a Parquet file; only a qubit Hamiltonian is stored as Parquet, not a {kind} snapshot"
        )));
    }
    if footer.metadata.get(KEY_FORMAT).map(String::as_str) != Some(HAMILTONIAN) {
        return Err(invalid(format!(
            "{source} is not a Mandacaru qubit-Hamiltonian Parquet file (expected {KEY_FORMAT} = '{HAMILTONIAN}')"
        )));
    }
    let version = unsigned_key(
        source,
        KEY_VERSION,
        footer.metadata.get(KEY_VERSION).map(String::as_str),
    )?;
    if version > VERSION {
        return Err(invalid(format!(
            "{source} uses Hamiltonian format version {version}, but this build understands up to {VERSION}"
        )));
    }
    let num_qubits = unsigned_key(
        source,
        KEY_NUM_QUBITS,
        footer.metadata.get(KEY_NUM_QUBITS).map(String::as_str),
    )?;
    let mapping = footer
        .metadata
        .get(KEY_MAPPING)
        .map(String::as_str)
        .unwrap_or("jordan_wigner");

    let mut sorted: Vec<&str> = footer.columns.iter().map(|(n, _)| n.as_str()).collect();
    sorted.sort_unstable();
    let require = |name: &str| {
        footer
            .columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, kind)| *kind)
            .ok_or_else(|| {
                invalid(format!(
                    "{source} is missing the '{name}' column (found {})",
                    listing(&sorted)
                ))
            })
    };
    let (pauli, real, imag) = (
        require(COLUMN_PAULI)?,
        require(COLUMN_REAL)?,
        require(COLUMN_IMAG)?,
    );
    if pauli != ColumnKind::Utf8 {
        return Err(invalid(format!(
            "{source}: the '{COLUMN_PAULI}' column must hold UTF-8 text"
        )));
    }
    if real != ColumnKind::Double {
        return Err(invalid(format!(
            "{source}: the '{COLUMN_REAL}' column must hold float64 values"
        )));
    }
    if imag != ColumnKind::Double {
        return Err(invalid(format!(
            "{source}: the '{COLUMN_IMAG}' column must hold float64 values"
        )));
    }

    let metadata_bytes: usize = footer
        .metadata
        .values()
        .map(String::len)
        .try_fold(0usize, usize::checked_add)
        .ok_or(Error::Overflow)?;
    let memory = ctx.reserve(product(&[metadata_bytes, KV_FACTOR])?.max(256))?;

    let num_particles = match footer.metadata.get(KEY_NUM_PARTICLES).map(String::as_str) {
        Some(text) => small_json_key(source, KEY_NUM_PARTICLES, text)?,
        None => Value::Null,
    };
    let n_spatial_orbitals = match footer
        .metadata
        .get(KEY_N_SPATIAL_ORBITALS)
        .map(String::as_str)
    {
        Some(text) => small_json_key(source, KEY_N_SPATIAL_ORBITALS, text)?,
        None => Value::Null,
    };
    let metadata = match footer.metadata.get(KEY_METADATA).map(String::as_str) {
        Some(text) => json_key(source, KEY_METADATA, text)?,
        None => json!({}),
    };
    let mut payload = Map::new();
    payload.insert("format".into(), json!(HAMILTONIAN));
    payload.insert("version".into(), json!(version));
    payload.insert("num_qubits".into(), json!(num_qubits));
    payload.insert("mapping".into(), json!(mapping));
    payload.insert("num_particles".into(), num_particles);
    payload.insert("n_spatial_orbitals".into(), n_spatial_orbitals);
    payload.insert("metadata".into(), metadata);
    payload.insert("terms".into(), json!([]));
    payload.insert("n_terms".into(), json!(footer.num_rows));
    Ok((Value::Object(payload), memory))
}

/// The header of a Hamiltonian handed over as terms, not as a JSON payload.
pub struct TermsHeader<'a> {
    pub num_qubits: usize,
    pub mapping: &'a str,
    pub num_particles: Option<[usize; 2]>,
    pub n_spatial_orbitals: Option<usize>,
    /// Whether the model is a spinor one (`metadata_json` carries `"spinor":true`): schema version 2.
    pub spinor: bool,
    /// The compact JSON text of the free-form metadata object.
    pub metadata_json: String,
}

/// Builds the Parquet table of a Hamiltonian given as `(label, real, imag)`
/// terms, with no JSON payload in between: the file is the one
/// `table_from_payload` gives for the same document. The caller guarantees
/// what the operator guarantees (labels of `num_qubits` letters I/X/Y/Z, the
/// particle counts consistent with the orbitals); what a table can still get
/// wrong, the register width and non-finite coefficients, is refused here.
pub fn table_from_terms(
    ctx: &Context,
    header: &TermsHeader<'_>,
    mut terms: Vec<(String, f64, f64)>,
) -> Result<Table> {
    if header.num_qubits > MAX_FILE_QUBITS {
        return Err(invalid("Pauli-string files support at most 50 qubits"));
    }
    if terms
        .iter()
        .any(|(_, re, im)| !re.is_finite() || !im.is_finite())
    {
        return Err(invalid("real coefficient must be finite"));
    }
    let optional = |value: Option<Value>| {
        serde_json::to_string(&value.unwrap_or(Value::Null)).map_err(|e| invalid(e.to_string()))
    };
    let mut metadata = BTreeMap::new();
    metadata.insert(KEY_FORMAT.to_owned(), HAMILTONIAN.to_owned());
    metadata.insert(
        KEY_VERSION.to_owned(),
        (1 + u64::from(header.spinor)).to_string(),
    );
    metadata.insert(KEY_NUM_QUBITS.to_owned(), header.num_qubits.to_string());
    metadata.insert(KEY_MAPPING.to_owned(), header.mapping.to_owned());
    metadata.insert(
        KEY_NUM_PARTICLES.to_owned(),
        optional(header.num_particles.map(|p| json!(p)))?,
    );
    metadata.insert(
        KEY_N_SPATIAL_ORBITALS.to_owned(),
        optional(header.n_spatial_orbitals.map(|n| json!(n)))?,
    );
    metadata.insert(KEY_METADATA.to_owned(), header.metadata_json.clone());
    terms.sort_by(|a, b| a.0.cmp(&b.0));
    let labels: Vec<&str> = terms.iter().map(|t| t.0.as_str()).collect();
    let pauli = Utf8Column::from_strs(ctx, &labels)?;
    drop(labels);
    let mut real = ctx.allocate::<f64>(terms.len())?;
    let mut imag = ctx.allocate::<f64>(terms.len())?;
    for ((slot_re, slot_im), term) in real
        .as_mut_slice()
        .iter_mut()
        .zip(imag.as_mut_slice())
        .zip(&terms)
    {
        *slot_re = term.1;
        *slot_im = term.2;
    }
    Ok(Table {
        columns: vec![
            (COLUMN_PAULI.to_owned(), Column::Utf8(pauli)),
            (COLUMN_REAL.to_owned(), Column::Double(real)),
            (COLUMN_IMAG.to_owned(), Column::Double(imag)),
        ],
        metadata,
    })
}

/// Builds the Parquet table of a Hamiltonian payload.
///
/// Rows are sorted by label bytes (`I < X < Y < Z`, the order the Python
/// writer used), so equal documents give equal files. Terms are written as
/// they are: duplicates are not merged. Everything that can be refused is
/// refused here, before any file exists.
pub(crate) fn table_from_payload(ctx: &Context, payload: &Value) -> Result<Table> {
    if payload["format"].as_str() != Some(HAMILTONIAN) {
        return Err(invalid(
            "only a qubit-Hamiltonian snapshot can be written as Parquet",
        ));
    }
    let version = integer(&payload["version"], "schema version")?;
    if !(1..=VERSION as usize).contains(&version) {
        return Err(invalid("unsupported snapshot schema version"));
    }
    let n = integer(&payload["num_qubits"], "qubit count")?;
    if n > MAX_FILE_QUBITS {
        return Err(invalid("Pauli-string files support at most 50 qubits"));
    }
    let rows = payload["terms"]
        .as_array()
        .ok_or_else(|| invalid("Pauli terms must be [label, real, imag] triples"))?;

    let mut metadata = BTreeMap::new();
    metadata.insert(KEY_FORMAT.to_owned(), HAMILTONIAN.to_owned());
    metadata.insert(KEY_VERSION.to_owned(), version.to_string());
    metadata.insert(KEY_NUM_QUBITS.to_owned(), n.to_string());
    metadata.insert(
        KEY_MAPPING.to_owned(),
        payload
            .get("mapping")
            .and_then(Value::as_str)
            .unwrap_or("jordan_wigner")
            .to_owned(),
    );
    let compact = |value: Option<&Value>, default: Value| -> Result<String> {
        serde_json::to_string(value.filter(|v| !v.is_null()).unwrap_or(&default))
            .map_err(|e| invalid(e.to_string()))
    };
    metadata.insert(
        KEY_NUM_PARTICLES.to_owned(),
        compact(payload.get("num_particles"), Value::Null)?,
    );
    metadata.insert(
        KEY_N_SPATIAL_ORBITALS.to_owned(),
        compact(payload.get("n_spatial_orbitals"), Value::Null)?,
    );
    metadata.insert(
        KEY_METADATA.to_owned(),
        compact(payload.get("metadata"), json!({}))?,
    );

    // One working vector of (label, real, imag) per row, charged first.
    let _work = ctx.reserve(product(&[rows.len(), 40])?)?;
    let mut entries: Vec<(&str, f64, f64)> = Vec::new();
    entries
        .try_reserve_exact(rows.len())
        .map_err(|_| Error::Allocation)?;
    for row in rows {
        let triple = row
            .as_array()
            .filter(|r| r.len() == 3)
            .ok_or_else(|| invalid("Pauli terms must be [label, real, imag] triples"))?;
        let label = triple[0]
            .as_str()
            .ok_or_else(|| invalid("Pauli label must be a string"))?;
        let part = |value: &Value, name: &str| {
            value
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| invalid(format!("{name} must be finite")))
        };
        entries.push((
            label,
            part(&triple[1], "real coefficient")?,
            part(&triple[2], "imaginary coefficient")?,
        ));
    }
    if !entries.windows(2).all(|w| w[0].0 <= w[1].0) {
        entries.sort_by(|a, b| a.0.cmp(b.0));
    }

    let labels: Vec<&str> = entries.iter().map(|e| e.0).collect();
    let pauli = Utf8Column::from_strs(ctx, &labels)?;
    drop(labels);
    let mut real = ctx.allocate::<f64>(entries.len())?;
    let mut imag = ctx.allocate::<f64>(entries.len())?;
    for ((slot_re, slot_im), entry) in real
        .as_mut_slice()
        .iter_mut()
        .zip(imag.as_mut_slice())
        .zip(&entries)
    {
        *slot_re = entry.1;
        *slot_im = entry.2;
    }
    Ok(Table {
        columns: vec![
            (COLUMN_PAULI.to_owned(), Column::Utf8(pauli)),
            (COLUMN_REAL.to_owned(), Column::Double(real)),
            (COLUMN_IMAG.to_owned(), Column::Double(imag)),
        ],
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::Document;
    use mandacaru_parquet::{self as parquet, Codec};
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    static SERIAL: AtomicUsize = AtomicUsize::new(0);

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "mandacaru-snapshot-table-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn context() -> Context {
        Context::new(Some(1), 256 << 20).unwrap()
    }

    fn payload() -> Value {
        json!({
            "format": HAMILTONIAN,
            "version": 1,
            "num_qubits": 4,
            "mapping": "jordan_wigner",
            "num_particles": [1, 1],
            "n_spatial_orbitals": 2,
            "metadata": {"energy_unit": "Ha", "driver": "test", "note": "caf\u{e9} \u{1F335}"},
            "terms": [
                ["IIII", 0.75, 0.0],
                ["IIIZ", -0.125, 0.0],
                ["XXYY", 0.0625, -0.5],
                ["ZZII", 1.5, 2.0],
            ],
        })
    }

    fn document(ctx: &Context, payload: &Value) -> Document {
        Document::parse(ctx, &payload.to_string(), HAMILTONIAN).unwrap()
    }

    #[test]
    fn json_and_parquet_documents_are_equal_after_validate() {
        let ctx = context();
        let dir = Directory::new();
        {
            let original = document(&ctx, &payload());
            let json_path = dir.file("h.json");
            original.save(&json_path).unwrap();
            for (name, codec) in [
                ("zstd.parquet", Codec::Zstd),
                ("none.parquet", Codec::Uncompressed),
            ] {
                let path = dir.file(name);
                original.save_parquet(&ctx, &path, codec).unwrap();
                let from_parquet = Document::read(&ctx, &path, HAMILTONIAN).unwrap();
                let from_json = Document::read(&ctx, &json_path, HAMILTONIAN).unwrap();
                assert_eq!(from_parquet.payload(), from_json.payload());
                assert_eq!(from_parquet.payload(), original.payload());
            }
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn writing_is_deterministic_and_sorts_rows() {
        let ctx = context();
        let dir = Directory::new();
        let mut shuffled = payload();
        shuffled["terms"].as_array_mut().unwrap().reverse();
        let sorted = document(&ctx, &payload());
        let reversed = document(&ctx, &shuffled);
        let (a, b, c) = (
            dir.file("a.parquet"),
            dir.file("b.parquet"),
            dir.file("c.parquet"),
        );
        sorted.save_parquet(&ctx, &a, Codec::Zstd).unwrap();
        sorted.save_parquet(&ctx, &b, Codec::Zstd).unwrap();
        reversed.save_parquet(&ctx, &c, Codec::Zstd).unwrap();
        assert_eq!(fs::read(&a).unwrap(), fs::read(&b).unwrap());
        assert_eq!(fs::read(&a).unwrap(), fs::read(&c).unwrap());
        let back = Document::read(&ctx, &c, HAMILTONIAN).unwrap();
        assert_eq!(back.payload(), sorted.payload());
        drop((back, sorted, reversed));
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn footer_entries_are_the_documented_compact_text() {
        let ctx = context();
        let dir = Directory::new();
        let path = dir.file("h.parquet");
        document(&ctx, &payload())
            .save_parquet(&ctx, &path, Codec::Zstd)
            .unwrap();
        let footer = parquet::read_metadata(&ctx, &path).unwrap();
        assert_eq!(footer.num_rows, 4);
        assert_eq!(footer.created_by, parquet::CREATED_BY);
        assert_eq!(footer.metadata[KEY_FORMAT], HAMILTONIAN);
        assert_eq!(footer.metadata[KEY_VERSION], "1");
        assert_eq!(footer.metadata[KEY_NUM_QUBITS], "4");
        assert_eq!(footer.metadata[KEY_MAPPING], "jordan_wigner");
        assert_eq!(footer.metadata[KEY_NUM_PARTICLES], "[1,1]");
        assert_eq!(footer.metadata[KEY_N_SPATIAL_ORBITALS], "2");
        assert!(footer.metadata[KEY_METADATA].contains("\"energy_unit\":\"Ha\""));
        assert_eq!(footer.metadata.len(), 7);
    }

    #[test]
    fn zero_terms_keeps_the_register_width() {
        let ctx = context();
        let dir = Directory::new();
        let mut empty = payload();
        empty["terms"] = json!([]);
        empty["num_qubits"] = json!(4);
        let doc = document(&ctx, &empty);
        for codec in [Codec::Zstd, Codec::Uncompressed] {
            let path = dir.file(&format!("empty-{}.parquet", codec.name()));
            doc.save_parquet(&ctx, &path, codec).unwrap();
            let back = Document::read(&ctx, &path, HAMILTONIAN).unwrap();
            assert_eq!(back.payload()["num_qubits"], json!(4));
            assert_eq!(back.payload()["terms"], json!([]));
        }
        drop(doc);
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn a_failed_conversion_creates_no_file() {
        let ctx = context();
        let dir = Directory::new();
        // 51 qubits cannot even be parsed.
        let mut wide = payload();
        wide["num_qubits"] = json!(51);
        wide["num_particles"] = Value::Null;
        wide["n_spatial_orbitals"] = Value::Null;
        wide["terms"] = json!([]);
        assert!(Document::parse(&ctx, &wide.to_string(), HAMILTONIAN).is_err());
        // A document altered after validation (a non-finite coefficient has no
        // JSON form, so `null` stands for it) and a 51-qubit register are
        // refused by the conversion, before the stage file exists.
        let mut nan = document(&ctx, &payload());
        nan.payload["terms"][1][1] = Value::Null;
        let path = dir.file("nan.parquet");
        let error = nan.save_parquet(&ctx, &path, Codec::Zstd).unwrap_err();
        assert!(error.to_string().contains("must be finite"), "{error}");
        let mut too_wide = document(&ctx, &payload());
        too_wide.payload["num_qubits"] = json!(51);
        let path51 = dir.file("wide.parquet");
        let error = too_wide
            .save_parquet(&ctx, &path51, Codec::Zstd)
            .unwrap_err();
        assert!(error.to_string().contains("at most 50 qubits"), "{error}");
        assert!(!path.exists() && !path51.exists());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
        let mut kind = document(&ctx, &payload());
        kind.payload["format"] = json!("mandacaru-wavefunction-checkpoint");
        assert!(kind.save_parquet(&ctx, &path, Codec::Zstd).is_err());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
    }

    #[test]
    fn a_failing_write_keeps_the_old_file() {
        let ctx = context();
        let dir = Directory::new();
        let path = dir.file("h.parquet");
        fs::write(&path, b"previous").unwrap();
        let mut bad = document(&ctx, &payload());
        bad.payload["terms"][0][0] = json!(7);
        assert!(bad.save_parquet(&ctx, &path, Codec::Zstd).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"previous");
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }

    /// A one-term table of the three Hamiltonian columns with the footer entries `kv`.
    fn bad_table(ctx: &Context, label: &str, real: f64, kv: &[(&str, &str)]) -> Table {
        Table {
            columns: vec![
                (
                    COLUMN_PAULI.into(),
                    Column::Utf8(Utf8Column::from_strs(ctx, &[label]).unwrap()),
                ),
                (
                    COLUMN_REAL.into(),
                    Column::Double(ctx.copy_slice(&[real]).unwrap()),
                ),
                (
                    COLUMN_IMAG.into(),
                    Column::Double(ctx.copy_slice(&[0.0]).unwrap()),
                ),
            ],
            metadata: kv
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        }
    }

    /// The error of `Document::read` on `table` written to a Parquet file.
    fn read_error(name: &str, table: &Table) -> String {
        let ctx = context();
        let dir = Directory::new();
        let path = dir.file(&format!("{name}.parquet"));
        parquet::write_table(&ctx, &path, table, &parquet::WriteOptions::default()).unwrap();
        let error = Document::read(&ctx, &path, HAMILTONIAN)
            .err()
            .unwrap_or_else(|| panic!("{name} should not load"));
        assert_eq!(ctx.memory_used(), 0, "{name}");
        error.to_string()
    }

    const REQUIRED: [(&str, &str); 3] = [
        (KEY_FORMAT, HAMILTONIAN),
        (KEY_VERSION, "1"),
        (KEY_NUM_QUBITS, "4"),
    ];

    #[test]
    fn a_foreign_file_is_not_a_hamiltonian() {
        let ctx = context();
        let wrong = [
            (KEY_FORMAT, "something-else"),
            (KEY_VERSION, "1"),
            (KEY_NUM_QUBITS, "4"),
        ];
        let missing = [(KEY_VERSION, "1"), (KEY_NUM_QUBITS, "4")];
        for (name, kv) in [
            ("no_kv", &[][..]),
            ("wrong_format", &wrong[..]),
            ("missing_format", &missing[..]),
        ] {
            let message = read_error(name, &bad_table(&ctx, "IIII", 1.0, kv));
            assert!(
                message.contains("is not a Mandacaru qubit-Hamiltonian Parquet file"),
                "{name}: {message}"
            );
        }
    }

    #[test]
    fn the_hamiltonian_rules_still_run_on_a_parquet_payload() {
        let ctx = context();
        let with = |extra: &[(&'static str, &'static str)]| {
            let mut kv = REQUIRED.to_vec();
            kv.extend_from_slice(extra);
            kv
        };
        let long = "I".repeat(51);
        let mut no_version = REQUIRED.to_vec();
        no_version.remove(1);
        let mut no_qubits = REQUIRED.to_vec();
        no_qubits.remove(2);
        let cases: Vec<(&str, Table, &str)> = vec![
            (
                "qubits_51",
                bad_table(
                    &ctx,
                    &long,
                    1.0,
                    &[
                        (KEY_FORMAT, HAMILTONIAN),
                        (KEY_VERSION, "1"),
                        (KEY_NUM_QUBITS, "51"),
                    ],
                ),
                "Pauli-string files support at most 50 qubits",
            ),
            (
                "bad_letter",
                bad_table(&ctx, "IIQZ", 1.0, &REQUIRED),
                "invalid Pauli letter",
            ),
            (
                "energy_unit_ev",
                bad_table(
                    &ctx,
                    "IIZZ",
                    1.0,
                    &with(&[("mandacaru.metadata", "{\"energy_unit\":\"eV\"}")]),
                ),
                "snapshot energies must be in Ha",
            ),
            (
                "version_0",
                bad_table(
                    &ctx,
                    "IIZZ",
                    1.0,
                    &[
                        (KEY_FORMAT, HAMILTONIAN),
                        (KEY_VERSION, "0"),
                        (KEY_NUM_QUBITS, "4"),
                    ],
                ),
                "unsupported snapshot schema version",
            ),
            (
                "unknown_mapping",
                bad_table(
                    &ctx,
                    "IIZZ",
                    1.0,
                    &with(&[("mandacaru.mapping", "no_such_mapping")]),
                ),
                "unsupported snapshot mapping",
            ),
            (
                "wrong_pauli_length",
                bad_table(&ctx, "IIZ", 1.0, &REQUIRED),
                "Pauli labels must match the register and coefficients must be finite",
            ),
            (
                "missing_version",
                bad_table(&ctx, "IIZZ", 1.0, &no_version),
                "lacks the mandacaru.version entry",
            ),
            (
                "missing_num_qubits",
                bad_table(&ctx, "IIZZ", 1.0, &no_qubits),
                "lacks the mandacaru.num_qubits entry",
            ),
            (
                "metadata_not_json",
                bad_table(
                    &ctx,
                    "IIZZ",
                    1.0,
                    &with(&[("mandacaru.metadata", "not json")]),
                ),
                "unreadable mandacaru.metadata entry",
            ),
            (
                "nonfinite_inf",
                bad_table(&ctx, "IIZZ", f64::INFINITY, &REQUIRED),
                "non-finite coefficient",
            ),
        ];
        for (name, table, fragment) in &cases {
            let message = read_error(name, table);
            assert!(message.contains(fragment), "{name}: {message}");
        }
        // A missing column names what was found.
        let mut no_imag = bad_table(&ctx, "IIZZ", 1.0, &REQUIRED);
        no_imag.columns.pop();
        let message = read_error("missing_imag", &no_imag);
        assert!(
            message.ends_with("is missing the 'imag' column (found ['pauli', 'real'])"),
            "{message}"
        );
        assert!(message.starts_with('\''), "{message}");
    }

    #[test]
    fn a_checkpoint_kind_refuses_a_parquet_file() {
        let ctx = context();
        let dir = Directory::new();
        let path = dir.file("h.parquet");
        document(&ctx, &payload())
            .save_parquet(&ctx, &path, Codec::Zstd)
            .unwrap();
        let error = Document::read(&ctx, &path, crate::persistence::CHECKPOINT)
            .err()
            .unwrap();
        assert!(error
            .to_string()
            .contains("qubit Hamiltonian is stored as Parquet"));
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn missing_optional_entries_take_their_defaults() {
        let ctx = context();
        let dir = Directory::new();
        let path = dir.file("required_only.parquet");
        parquet::write_table(
            &ctx,
            &path,
            &bad_table(&ctx, "IIZZ", 1.0, &REQUIRED),
            &parquet::WriteOptions::default(),
        )
        .unwrap();
        let doc = Document::read(&ctx, &path, HAMILTONIAN).unwrap();
        let p = doc.payload();
        assert_eq!(p["mapping"], json!("jordan_wigner"));
        assert!(p["num_particles"].is_null() && p["n_spatial_orbitals"].is_null());
        assert_eq!(p["metadata"], json!({}));
    }

    #[test]
    fn the_budget_refuses_before_the_payload_is_built() {
        let ctx = context();
        let dir = Directory::new();
        let mut big = payload();
        let terms: Vec<Value> = (0..2000)
            .map(|i| {
                json!([
                    format!("{:04}", i)
                        .replace(['8', '9'], "X")
                        .replace(['0'], "I")
                        .replace('1', "Y")
                        .replace('2', "Z")
                        .replace('3', "X")
                        .replace(['4', '5', '6', '7'], "Z"),
                    0.5,
                    0.0
                ])
            })
            .collect();
        big["terms"] = Value::Array(terms);
        let path = dir.file("big.parquet");
        document(&ctx, &big)
            .save_parquet(&ctx, &path, Codec::Zstd)
            .unwrap();
        // The table sits in the roomy context; the payload built from it is
        // charged to the small one and refused before it exists.
        let roomy = context();
        let table = parquet::read_table(&roomy, &path).unwrap();
        let small = Context::new(Some(1), 100 << 10).unwrap();
        match Document::from_table(&small, &table, HAMILTONIAN, "'big.parquet'") {
            Err(Error::Budget { .. }) => {}
            other => panic!("expected a budget error, got {:?}", other.err()),
        }
        assert_eq!(small.memory_used(), 0);
        drop(table);
        // A whole-file read under a budget below the table is refused too.
        let tiny = Context::new(Some(1), 8 << 10).unwrap();
        match Document::read(&tiny, &path, HAMILTONIAN) {
            Err(Error::Budget { .. }) => {}
            other => panic!("expected a budget error, got {:?}", other.err()),
        }
        assert_eq!(tiny.memory_used(), 0);
        assert_eq!(roomy.memory_used(), 0);
    }

    #[test]
    fn read_header_on_valid_parquet_and_json() {
        let ctx = context();
        let dir = Directory::new();
        let original = document(&ctx, &payload());
        let json_path = dir.file("h.json");
        original.save(&json_path).unwrap();

        for (name, codec) in [
            ("zstd.parquet", Codec::Zstd),
            ("none.parquet", Codec::Uncompressed),
        ] {
            let path = dir.file(name);
            original.save_parquet(&ctx, &path, codec).unwrap();

            let header = Document::read_header(&ctx, &path, HAMILTONIAN).unwrap();
            let p = header.payload();
            assert_eq!(p["format"], HAMILTONIAN);
            assert_eq!(p["version"], 1);
            assert_eq!(p["num_qubits"], 4);
            assert_eq!(p["mapping"], "jordan_wigner");
            assert_eq!(p["num_particles"], json!([1, 1]));
            assert_eq!(p["n_spatial_orbitals"], 2);
            assert_eq!(p["n_terms"], 4);
            assert_eq!(p["terms"], json!([]));
            assert_eq!(p["metadata"], payload()["metadata"]);
        }

        let json_header = Document::read_header(&ctx, &json_path, HAMILTONIAN).unwrap();
        let jp = json_header.payload();
        assert_eq!(jp["format"], HAMILTONIAN);
        assert_eq!(jp["version"], 1);
        assert_eq!(jp["num_qubits"], 4);
        assert_eq!(jp["mapping"], "jordan_wigner");
        assert_eq!(jp["num_particles"], json!([1, 1]));
        assert_eq!(jp["n_spatial_orbitals"], 2);
        assert_eq!(jp["n_terms"], 4);
        assert_eq!(jp["terms"], json!([]));
        assert_eq!(jp["metadata"], payload()["metadata"]);

        drop((original, json_header));
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn read_header_never_reads_data_pages_even_if_corrupted() {
        let ctx = context();
        let dir = Directory::new();
        let original = document(&ctx, &payload());
        let path = dir.file("valid.parquet");
        original.save_parquet(&ctx, &path, Codec::Zstd).unwrap();

        let mut bytes = fs::read(&path).unwrap();
        let len = bytes.len();
        assert!(len > 12);
        let footer_len = u32::from_le_bytes(bytes[len - 8..len - 4].try_into().unwrap()) as usize;
        let data_end = len - 8 - footer_len;
        assert!(data_end > 4);
        // Overwrite all data pages in the middle of the file with 0xFF.
        for b in &mut bytes[4..data_end] {
            *b = 0xFF;
        }
        let corrupt_path = dir.file("corrupt.parquet");
        fs::write(&corrupt_path, &bytes).unwrap();

        // Reading the full document must fail because data pages are garbage.
        assert!(Document::read(&ctx, &corrupt_path, HAMILTONIAN).is_err());

        // But read_header must succeed because it only parses the footer trailer!
        let header = Document::read_header(&ctx, &corrupt_path, HAMILTONIAN).unwrap();
        let p = header.payload();
        assert_eq!(p["format"], HAMILTONIAN);
        assert_eq!(p["num_qubits"], 4);
        assert_eq!(p["n_terms"], 4);
        assert_eq!(p["terms"], json!([]));
        assert_eq!(p["mapping"], "jordan_wigner");

        drop(original);
        drop(header);
        assert_eq!(ctx.memory_used(), 0);
    }

    #[test]
    fn read_header_rejects_invalid_headers() {
        let ctx = context();

        let dir = Directory::new();
        let long = "I".repeat(51);
        let mut no_imag = bad_table(&ctx, "IIZZ", 1.0, &REQUIRED);
        no_imag.columns.pop();
        let mut mapping = REQUIRED.to_vec();
        mapping.push(("mandacaru.mapping", "no_such_mapping"));
        let cases: Vec<(&str, Table, &str)> = vec![
            (
                "missing imag",
                no_imag,
                "is missing the 'imag' column (found ['pauli', 'real'])",
            ),
            (
                "version 0",
                bad_table(
                    &ctx,
                    "IIZZ",
                    1.0,
                    &[
                        (KEY_FORMAT, HAMILTONIAN),
                        (KEY_VERSION, "0"),
                        (KEY_NUM_QUBITS, "4"),
                    ],
                ),
                "unsupported snapshot schema version",
            ),
            (
                "51 qubits",
                bad_table(
                    &ctx,
                    &long,
                    1.0,
                    &[
                        (KEY_FORMAT, HAMILTONIAN),
                        (KEY_VERSION, "1"),
                        (KEY_NUM_QUBITS, "51"),
                    ],
                ),
                "Pauli-string files support at most 50 qubits",
            ),
            (
                "bad mapping",
                bad_table(&ctx, "IIZZ", 1.0, &mapping),
                "unsupported snapshot mapping",
            ),
        ];
        for (name, table, fragment) in &cases {
            let path = dir.file(&format!("{}.parquet", name.replace(' ', "_")));
            parquet::write_table(&ctx, &path, table, &parquet::WriteOptions::default()).unwrap();
            let err = Document::read_header(&ctx, &path, HAMILTONIAN)
                .err()
                .unwrap_or_else(|| panic!("{name} should fail"));
            assert!(err.to_string().contains(fragment), "{name}: {err}");
        }
        drop(cases);

        // Also test programmatic creation for wrong column type and wrong format
        // Wrong column type: real is Utf8
        let mut meta = BTreeMap::new();
        meta.insert(KEY_FORMAT.into(), HAMILTONIAN.into());
        meta.insert(KEY_VERSION.into(), "1".into());
        meta.insert(KEY_NUM_QUBITS.into(), "4".into());
        let bad_type_table = Table {
            columns: vec![
                (
                    COLUMN_PAULI.into(),
                    Column::Utf8(Utf8Column::from_strs(&ctx, &["IIII"]).unwrap()),
                ),
                (
                    COLUMN_REAL.into(),
                    Column::Utf8(Utf8Column::from_strs(&ctx, &["not-a-double"]).unwrap()),
                ),
                (
                    COLUMN_IMAG.into(),
                    Column::Double(ctx.copy_slice(&[0.0]).unwrap()),
                ),
            ],
            metadata: meta,
        };
        let bad_type_path = dir.file("bad_type.parquet");
        parquet::write_table(
            &ctx,
            &bad_type_path,
            &bad_type_table,
            &parquet::WriteOptions::default(),
        )
        .unwrap();
        let err = Document::read_header(&ctx, &bad_type_path, HAMILTONIAN)
            .err()
            .expect("bad real column type should fail");
        assert!(
            err.to_string()
                .contains("the 'real' column must hold float64 values"),
            "{err}"
        );
        drop(bad_type_table);

        // Wrong snapshot kind:
        let valid_path = dir.file("valid.parquet");
        document(&ctx, &payload())
            .save_parquet(&ctx, &valid_path, Codec::Zstd)
            .unwrap();
        let err = Document::read_header(&ctx, &valid_path, "mandacaru-wavefunction-checkpoint")
            .err()
            .expect("wrong snapshot kind should fail");
        assert!(
            err.to_string()
                .contains("is a Parquet file; only a qubit Hamiltonian is stored as Parquet"),
            "{err}"
        );

        assert_eq!(ctx.memory_used(), 0);
    }
}
