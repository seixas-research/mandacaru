//! Helpers shared by the Parquet test binaries (`parquet_errors.rs`,
//! `parquet_memory.rs`): scratch directories, the corpus of written files and the
//! seeded file mutator. Each binary uses a different subset.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use mandacaru_core::{persistence::Document, persistence::HAMILTONIAN};
use mandacaru_math::Context;
use mandacaru_parquet::{format::codec as codec_id, format::FileMetaData, format::PageHeader};
use mandacaru_parquet::{write_table, Codec, Column, Table, Utf8Column, WriteOptions};

static SERIAL: AtomicUsize = AtomicUsize::new(0);

pub struct Directory(PathBuf);

impl Directory {
    pub fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru-parquet-test-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The corpus of well-formed files the sweeps and the hand-edited footers start from: Hamiltonian
/// and generic tables written by `mandacaru_parquet` in memory, in both codecs, with one
/// row group or several, with zero rows, as `(name, bytes)` sorted by name.
pub fn corpus() -> &'static [(String, Vec<u8>)] {
    static CORPUS: OnceLock<Vec<(String, Vec<u8>)>> = OnceLock::new();
    CORPUS.get_or_init(build_corpus)
}

fn build_corpus() -> Vec<(String, Vec<u8>)> {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let dir = Directory::new();
    let letters = ['I', 'X', 'Y', 'Z'];
    let terms = |rows: usize| -> Vec<serde_json::Value> {
        (0..rows)
            .map(|i| {
                let label: String = (0..4).map(|q| letters[(i >> (2 * q)) & 3]).collect();
                serde_json::json!([
                    label,
                    0.0625 * i as f64 - 0.5,
                    if i % 3 == 0 { 0.25 } else { 0.0 }
                ])
            })
            .collect()
    };
    let hamiltonian = |rows: usize| {
        let payload = serde_json::json!({
            "format": HAMILTONIAN,
            "version": 1,
            "num_qubits": 4,
            "mapping": "jordan_wigner",
            "num_particles": [1, 1],
            "n_spatial_orbitals": 2,
            "metadata": {"energy_unit": "Ha", "note": "café 🌵"},
            "terms": terms(rows),
        });
        Document::from_value(&ctx, payload, HAMILTONIAN)
            .unwrap()
            .to_table(&ctx)
            .unwrap()
    };
    let strings = [
        "",
        "I",
        "áéîõü",
        "∑∫∂",
        "🌵",
        "a\0b",
        "IXYZ",
        "ZZZZ",
        "long ".repeat(40).leak(),
    ];
    let values = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE / 4.0,
        1.5,
        2.5,
        -7.25,
        1e300,
    ];
    let generic = Table {
        columns: vec![
            (
                "s".into(),
                Column::Utf8(Utf8Column::from_strs(&ctx, &strings).unwrap()),
            ),
            ("d".into(), Column::Double(ctx.copy_slice(&values).unwrap())),
        ],
        metadata: BTreeMap::from([
            ("k.one".to_owned(), "1".to_owned()),
            ("k.empty".to_owned(), String::new()),
        ]),
    };
    let mut files = Vec::new();
    for (codec, label) in [(Codec::Zstd, "zstd"), (Codec::Uncompressed, "uncompressed")] {
        let single = WriteOptions {
            codec,
            ..WriteOptions::default()
        };
        let many = WriteOptions {
            codec,
            row_group_rows: 7,
            page_rows: 3,
        };
        for (name, table, options) in [
            (
                format!("hamiltonian/{label}.parquet"),
                hamiltonian(20),
                &single,
            ),
            (
                format!("hamiltonian/{label}_multi_page.parquet"),
                hamiltonian(20),
                &many,
            ),
            (
                format!("hamiltonian/{label}_empty.parquet"),
                hamiltonian(0),
                &single,
            ),
        ] {
            let path = dir.file("corpus.parquet");
            write_table(&ctx, &path, &table, options).unwrap();
            files.push((name, fs::read(&path).unwrap()));
        }
        for (name, options) in [
            (format!("generic/{label}.parquet"), &single),
            (format!("generic/{label}_multi_page.parquet"), &many),
        ] {
            let path = dir.file("corpus.parquet");
            write_table(&ctx, &path, &generic, options).unwrap();
            files.push((name, fs::read(&path).unwrap()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

pub fn fixture(name: &str) -> Vec<u8> {
    corpus()
        .iter()
        .find(|(candidate, _)| candidate == name)
        .unwrap_or_else(|| panic!("no corpus file {name}"))
        .1
        .clone()
}

/// The part of a file a mutation aims at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Head,
    Footer,
    Trailer,
    PageHeader,
    ZstdBody,
    SnappyBody,
    PlainBody,
}

pub struct Target {
    pub name: String,
    pub bytes: Vec<u8>,
    pub parts: Vec<(Part, Range<usize>)>,
}

/// Splits a well-formed file into the regions a mutation aims at, using the
/// public footer and page-header parsers.
pub fn target(name: &str) -> Target {
    let bytes = fixture(name);
    let n = bytes.len();
    let footer_len = u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap()) as usize;
    let footer_start = n - 8 - footer_len;
    let mut parts = vec![
        (Part::Head, 0..4),
        (Part::Footer, footer_start..n - 8),
        (Part::Trailer, n - 8..n),
    ];
    let meta = FileMetaData::from_bytes(&bytes[footer_start..n - 8]).unwrap();
    for group in &meta.row_groups {
        for chunk in &group.columns {
            let m = &chunk.meta_data;
            let mut at = m.start_offset() as usize;
            let end = at + m.total_compressed_size as usize;
            while at < end {
                let (header, header_len) = PageHeader::from_bytes(&bytes[at..end]).unwrap();
                parts.push((Part::PageHeader, at..at + header_len));
                let body = at + header_len..at + header_len + header.compressed_page_size as usize;
                let kind = match m.codec {
                    codec_id::ZSTD => Part::ZstdBody,
                    codec_id::SNAPPY => Part::SnappyBody,
                    _ => Part::PlainBody,
                };
                at = body.end;
                if !body.is_empty() {
                    parts.push((kind, body));
                }
            }
        }
    }
    Target {
        name: name.to_owned(),
        bytes,
        parts,
    }
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Values that sit on the edge of a length, count or size field.
const EDGES: [u8; 9] = [0x00, 0x01, 0x7f, 0x80, 0x81, 0xfe, 0xff, 0x0f, 0xf0];

/// Applies one random mutation inside `range` (insertions and removals shift
/// the rest of the file, so offsets and lengths go stale as well).
pub fn mutate(rng: &mut Rng, bytes: &mut Vec<u8>, range: &Range<usize>) -> &'static str {
    let at = range.start + rng.below(range.len());
    match rng.below(8) {
        0 => {
            for _ in 0..1 + rng.below(4) {
                let p = range.start + rng.below(range.len());
                bytes[p] = rng.next() as u8;
            }
            "random bytes"
        }
        1 => {
            bytes[at] ^= 1 << rng.below(8);
            "bit flip"
        }
        2 => {
            bytes[at] = EDGES[rng.below(EDGES.len())];
            "edge byte"
        }
        3 => {
            let length = 1 + rng.below(32.min(range.end - at));
            let value = EDGES[rng.below(EDGES.len())];
            bytes[at..at + length].fill(value);
            "range fill"
        }
        4 => {
            let length = 1 + rng.below(16);
            let junk: Vec<u8> = (0..length).map(|_| rng.next() as u8).collect();
            bytes.splice(at..at, junk);
            "insertion"
        }
        5 => {
            let length = 1 + rng.below(16.min(range.end - at));
            bytes.drain(at..at + length);
            "removal"
        }
        6 => {
            bytes.truncate(at);
            "truncation"
        }
        _ => {
            // Overwrite a little-endian u32 with a large number.
            let end = (at + 4).min(bytes.len());
            let value = [0xffu8, 0xff, 0xff, 0x7f];
            bytes[at..end].copy_from_slice(&value[..end - at]);
            "large u32"
        }
    }
}
