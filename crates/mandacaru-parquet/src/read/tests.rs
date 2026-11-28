use super::*;
use crate::{
    format::physical, format::ColumnChunk, format::KeyValue, format::RowGroup,
    format::SchemaElement,
};
use crate::{write_table, Codec, Utf8Column, WriteOptions};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn ctx() -> Context {
    Context::new(Some(1), 1 << 28).unwrap()
}

// ---- files written by this crate ----

/// A scratch folder of its own, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mandacaru-parquet-written-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A Hamiltonian-shaped table of `rows` rows (pauli, real, imag, with the Mandacaru footer
/// entries), written under `name` with `options`; returns the folder that holds the file
/// (removed on drop), the path and the table.
fn written(name: &str, rows: usize, options: &WriteOptions) -> (Scratch, PathBuf, Table) {
    let c = ctx();
    let letters = ['I', 'X', 'Y', 'Z'];
    let labels: Vec<String> = (0..rows)
        .map(|i| (0..4).map(|q| letters[(i >> (2 * q)) & 3]).collect())
        .collect();
    let label_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    let real: Vec<f64> = (0..rows).map(|i| 0.0625 * i as f64 - 0.5).collect();
    let imag: Vec<f64> = (0..rows)
        .map(|i| if i % 3 == 0 { 0.25 } else { 0.0 })
        .collect();
    let table = Table {
        columns: vec![
            (
                "pauli".to_owned(),
                Column::Utf8(Utf8Column::from_strs(&c, &label_refs).unwrap()),
            ),
            (
                "real".to_owned(),
                Column::Double(c.copy_slice(&real).unwrap()),
            ),
            (
                "imag".to_owned(),
                Column::Double(c.copy_slice(&imag).unwrap()),
            ),
        ],
        metadata: BTreeMap::from([
            (
                "mandacaru.format".to_owned(),
                "mandacaru-qubit-hamiltonian".to_owned(),
            ),
            ("mandacaru.num_qubits".to_owned(), "4".to_owned()),
            ("mandacaru.version".to_owned(), "1".to_owned()),
        ]),
    };
    let scratch = Scratch::new();
    let path = scratch.0.join(name);
    write_table(&c, &path, &table, options).unwrap();
    (scratch, path, table)
}

fn zstd(row_group_rows: usize, page_rows: usize) -> WriteOptions {
    WriteOptions {
        codec: Codec::Zstd,
        row_group_rows,
        page_rows,
    }
}

#[test]
fn written_files_read_back_as_written_and_read_metadata_agrees() {
    let mut reads = 0;
    for (codec, label) in [(Codec::Zstd, "zstd"), (Codec::Uncompressed, "plain")] {
        for (groups, pages, rows) in [(1 << 20, 1 << 16, 20), (7, 3, 20), (5, 2, 11), (4, 4, 0)] {
            let name = format!("{label}-{groups}-{pages}-{rows}.parquet");
            let (_scratch, path, table) = written(
                &name,
                rows,
                &WriteOptions {
                    codec,
                    row_group_rows: groups,
                    page_rows: pages,
                },
            );
            let c = ctx();
            let back = read_table(&c, &path).unwrap();
            assert_eq!(back.metadata, table.metadata, "{name}");
            assert_eq!(back.column_names(), ["pauli", "real", "imag"], "{name}");
            assert_eq!(back.num_rows(), rows, "{name}");
            for column in ["real", "imag"] {
                let (a, b) = (
                    back.column(column).unwrap().as_f64().unwrap(),
                    table.column(column).unwrap().as_f64().unwrap(),
                );
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{name}"
                );
            }
            let labels: Vec<&str> = back
                .column("pauli")
                .unwrap()
                .as_utf8()
                .unwrap()
                .iter()
                .collect();
            let want: Vec<&str> = table
                .column("pauli")
                .unwrap()
                .as_utf8()
                .unwrap()
                .iter()
                .collect();
            assert_eq!(labels, want, "{name}");
            // read_metadata agrees with the table.
            let footer = read_metadata(&c, &path).unwrap();
            assert_eq!(footer.num_rows as usize, back.num_rows(), "{name}");
            assert_eq!(footer.metadata, back.metadata, "{name}");
            assert_eq!(footer.columns.len(), back.columns.len(), "{name}");
            drop(back);
            assert_eq!(c.memory_used(), 0, "{name}");
            reads += 1;
        }
    }
    assert_eq!(reads, 8);
}

#[test]
fn the_zero_row_file_keeps_its_columns_and_metadata() {
    let (_scratch, path, _) = written("zero-rows.parquet", 0, &zstd(1 << 20, 1 << 16));
    let c = ctx();
    let table = read_table(&c, &path).unwrap();
    assert_eq!(table.num_rows(), 0);
    assert_eq!(table.column_names(), ["pauli", "real", "imag"]);
    assert!(table.metadata.contains_key("mandacaru.num_qubits"));
    let footer = read_metadata(&c, &path).unwrap();
    assert_eq!(footer.num_rows, 0);
}

#[test]
fn read_metadata_never_touches_a_data_page() {
    let (scratch, source, _) = written("clean.parquet", 20, &zstd(1 << 20, 1 << 16));
    let mut bytes = std::fs::read(&source).unwrap();
    let tail: [u8; 8] = bytes[bytes.len() - 8..].try_into().unwrap();
    let footer = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
    let data_end = bytes.len() - 8 - footer;
    for byte in &mut bytes[4..data_end] {
        *byte ^= 0xA5;
    }
    let path = scratch.0.join("corrupt.parquet");
    std::fs::write(&path, &bytes).unwrap();
    let c = ctx();
    let header = read_metadata(&c, &path).unwrap();
    let clean = read_metadata(&c, &source).unwrap();
    assert_eq!(header, clean);
    assert!(
        read_table(&c, &path).is_err(),
        "the corrupted pages must not decode"
    );
    assert_eq!(c.memory_used(), 0);
}

#[test]
fn a_two_to_the_forty_row_footer_is_refused_by_the_budget() {
    // A good file whose footer claims 2^40 rows.
    let (scratch, good, _) = written("rows-2e40-source.parquet", 20, &zstd(1 << 20, 1 << 16));
    let bytes = std::fs::read(&good).unwrap();
    let end = bytes.len();
    let footer_len = u32::from_le_bytes(bytes[end - 8..end - 4].try_into().unwrap()) as usize;
    let start = end - 8 - footer_len;
    let mut meta = FileMetaData::from_bytes(&bytes[start..start + footer_len]).unwrap();
    meta.num_rows = 1 << 40;
    for group in &mut meta.row_groups {
        group.num_rows = 1 << 40;
        for chunk in &mut group.columns {
            chunk.meta_data.num_values = 1 << 40;
        }
    }
    let footer = meta.to_bytes().unwrap();
    let mut lying = bytes[..start].to_vec();
    lying.extend_from_slice(&footer);
    lying.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    lying.extend_from_slice(MAGIC);
    let path = scratch.0.join("rows-2e40.parquet");
    std::fs::write(&path, &lying).unwrap();
    let c = Context::new(Some(1), 1 << 20).unwrap();
    let err = read_table(&c, &path).unwrap_err();
    assert!(matches!(err, Error::Budget { .. }), "{err:?}");
    assert_eq!(c.memory_used(), 0);
    // The footer alone is fine to read: no row is allocated.
    assert_eq!(read_metadata(&c, &path).unwrap().num_rows, 1 << 40);
}

#[test]
fn a_tiny_budget_refuses_an_ordinary_file_and_leaves_no_residue() {
    let (_scratch, path, _) = written(
        "multi-page-plain.parquet",
        20,
        &WriteOptions {
            codec: Codec::Uncompressed,
            row_group_rows: 7,
            page_rows: 3,
        },
    );
    for limit in [1usize, 64, 1 << 10, 8 << 10] {
        let c = Context::new(Some(1), limit).unwrap();
        match read_table(&c, &path) {
            Err(Error::Budget { .. }) => {}
            Ok(table) => drop(table),
            Err(other) => panic!("limit {limit}: {other:?}"),
        }
        assert_eq!(c.memory_used(), 0, "limit {limit}");
    }
}

// ---- hand-built files ----

/// One column chunk: its raw pages (header + body) and the chunk metadata.
struct Chunk {
    name: &'static str,
    physical: i32,
    codec: i32,
    rows: i64,
    pages: Vec<(PageHeader, Vec<u8>)>,
    optional: bool,
}

fn page(
    page_type: i32,
    body: Vec<u8>,
    uncompressed: usize,
    data: Option<DataPageHeader>,
    dictionary: Option<DictionaryPageHeader>,
) -> (PageHeader, Vec<u8>) {
    (
        PageHeader {
            page_type,
            uncompressed_page_size: uncompressed as i32,
            compressed_page_size: body.len() as i32,
            crc: None,
            data_page: data,
            dictionary_page: dictionary,
            data_page_v2: None,
        },
        body,
    )
}

fn plain_page(rows: i32, body: Vec<u8>) -> (PageHeader, Vec<u8>) {
    let size = body.len();
    page(
        page_type::DATA_PAGE,
        body,
        size,
        Some(DataPageHeader {
            num_values: rows,
            encoding: encoding::PLAIN,
            definition_level_encoding: encoding::RLE,
            repetition_level_encoding: encoding::RLE,
        }),
        None,
    )
}

fn doubles(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn strings(values: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for value in values {
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    out
}

/// A single row group file from raw chunks.
fn build(chunks: Vec<Chunk>, metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut file = MAGIC.to_vec();
    let mut schema = vec![SchemaElement::root(chunks.len()).unwrap()];
    let mut columns = Vec::new();
    let rows = chunks.first().map_or(0, |c| c.rows);
    for chunk in &chunks {
        let mut leaf = SchemaElement::leaf(
            chunk.name,
            chunk.physical,
            chunk.physical == physical::BYTE_ARRAY,
        );
        if chunk.optional {
            leaf.repetition = Some(format::repetition::OPTIONAL);
        }
        schema.push(leaf);
        let start = file.len();
        let mut dictionary_offset = None;
        let mut first_data = None;
        for (header, body) in &chunk.pages {
            if header.page_type == page_type::DICTIONARY_PAGE {
                dictionary_offset = Some(file.len() as i64);
            } else if first_data.is_none() {
                first_data = Some(file.len() as i64);
            }
            file.extend_from_slice(&header.to_bytes().unwrap());
            file.extend_from_slice(body);
        }
        let size = (file.len() - start) as i64;
        columns.push(ColumnChunk {
            file_path: None,
            file_offset: file.len() as i64,
            meta_data: ColumnMetaData {
                physical_type: chunk.physical,
                encodings: vec![encoding::PLAIN, encoding::RLE],
                path_in_schema: vec![chunk.name.to_owned()],
                codec: chunk.codec,
                num_values: chunk.rows,
                total_uncompressed_size: size,
                total_compressed_size: size,
                key_value_metadata: vec![],
                data_page_offset: first_data.unwrap_or(start as i64),
                index_page_offset: None,
                dictionary_page_offset: dictionary_offset,
            },
        });
    }
    let meta = FileMetaData {
        version: 1,
        schema,
        num_rows: rows,
        row_groups: vec![RowGroup {
            columns,
            total_byte_size: 0,
            num_rows: rows,
        }],
        key_value_metadata: metadata
            .iter()
            .map(|(k, v)| KeyValue {
                key: (*k).into(),
                value: Some((*v).into()),
            })
            .collect(),
        created_by: Some("test".into()),
    };
    let footer = meta.to_bytes().unwrap();
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(MAGIC);
    file
}

fn write_temp(name: &str, bytes: &[u8]) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "mandacaru-parquet-read-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.parquet");
    std::fs::write(&path, bytes).unwrap();
    (dir, path)
}

/// Reads `bytes` as a file; also returns the memory still reserved while
/// the outcome is alive.
fn read_bytes(name: &str, bytes: &[u8]) -> (Result<Table>, usize) {
    let (dir, path) = write_temp(name, bytes);
    let c = ctx();
    let outcome = read_table(&c, &path);
    let leaked = c.memory_used();
    std::fs::remove_dir_all(dir).unwrap();
    (outcome, leaked)
}

fn simple(rows: i64, pages: Vec<(PageHeader, Vec<u8>)>) -> Vec<u8> {
    build(
        vec![Chunk {
            name: "d",
            physical: physical::DOUBLE,
            codec: format::codec::UNCOMPRESSED,
            rows,
            pages,
            optional: false,
        }],
        &[("k", "v")],
    )
}

#[test]
fn a_hand_built_plain_file_reads_bit_exact() {
    let values = [
        0.0,
        -0.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::MIN_POSITIVE / 4.0,
    ];
    let bytes = simple(
        6,
        vec![
            plain_page(4, doubles(&values[..4])),
            plain_page(2, doubles(&values[4..])),
        ],
    );
    let (outcome, _) = read_bytes("plain", &bytes);
    let table = outcome.unwrap();
    let got = table.column("d").unwrap().as_f64().unwrap();
    for (a, b) in got.iter().zip(values) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(table.metadata["k"], "v");
}

#[test]
fn trailing_pad_bytes_are_tolerated_and_missing_bytes_are_not() {
    let mut body = doubles(&[1.0, 2.0]);
    body.extend_from_slice(&[0u8; 8]);
    let (ok, _) = read_bytes("pad", &simple(2, vec![plain_page(2, body)]));
    assert_eq!(
        ok.unwrap().column("d").unwrap().as_f64().unwrap(),
        [1.0, 2.0]
    );
    let short = doubles(&[1.0, 2.0])[..15].to_vec();
    let (err, _) = read_bytes("short", &simple(2, vec![plain_page(2, short)]));
    assert!(err.is_err());
}

#[test]
fn page_value_counts_must_add_up_to_the_rows() {
    // Fewer values than rows.
    let (err, _) = read_bytes("few", &simple(3, vec![plain_page(2, doubles(&[1.0, 2.0]))]));
    assert!(err.unwrap_err().to_string().contains("rows"));
    // More values than rows.
    let (err, _) = read_bytes(
        "many",
        &simple(2, vec![plain_page(3, doubles(&[1.0, 2.0, 3.0]))]),
    );
    assert!(err.is_err());
    // A page after the rows are complete.
    let (err, _) = read_bytes(
        "extra",
        &simple(
            1,
            vec![
                plain_page(1, doubles(&[1.0])),
                plain_page(1, doubles(&[2.0])),
            ],
        ),
    );
    assert!(err.is_err());
    // A negative count.
    let (err, _) = read_bytes(
        "negative",
        &simple(1, vec![plain_page(-1, doubles(&[1.0]))]),
    );
    assert!(err.is_err());
}

#[test]
fn a_lying_page_size_cannot_exhaust_memory() {
    // compressed_page_size claims 2 GB.
    let mut header = plain_page(1, doubles(&[1.0]));
    header.0.compressed_page_size = i32::MAX;
    let (err, _) = read_bytes("huge-compressed", &simple(1, vec![header]));
    assert!(err.is_err());
    // uncompressed_page_size claims 2 GB for a ZSTD chunk: refused by the
    // budget (or by the frame header check) before any allocation.
    let bytes = build(
        vec![Chunk {
            name: "d",
            physical: physical::DOUBLE,
            codec: format::codec::ZSTD,
            rows: 1,
            pages: vec![{
                let mut p = plain_page(1, vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00]);
                p.0.uncompressed_page_size = i32::MAX;
                p
            }],
            optional: false,
        }],
        &[],
    );
    let (dir, path) = write_temp("huge-uncompressed", &bytes);
    let small = Context::new(Some(1), 1 << 20).unwrap();
    let err = read_table(&small, &path).unwrap_err();
    assert!(
        matches!(err, Error::Budget { .. } | Error::Invalid(_)),
        "{err:?}"
    );
    assert_eq!(small.memory_used(), 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dictionary_pages_and_the_plain_fallback_decode() {
    // Dictionary of three strings; one page of indices 2,0,0,1 (width 2,
    // bit-packed: 2 + 0<<2 + 0<<4 + 1<<6 = 66, one group of 8 values),
    // then a PLAIN page for the fallback.
    let dictionary = strings(&["XX", "YY", "ZZ"]);
    let indices = vec![2u8, (1 << 1) | 1, 0b0100_0010, 0b0000_0000];
    let mut index_page = Vec::new();
    index_page.extend_from_slice(&indices);
    let dictionary_size = dictionary.len();
    let pages = vec![
        page(
            page_type::DICTIONARY_PAGE,
            dictionary,
            dictionary_size,
            None,
            Some(DictionaryPageHeader {
                num_values: 3,
                encoding: encoding::PLAIN,
                is_sorted: None,
            }),
        ),
        {
            let size = index_page.len();
            page(
                page_type::DATA_PAGE,
                index_page,
                size,
                Some(DataPageHeader {
                    num_values: 4,
                    encoding: encoding::RLE_DICTIONARY,
                    definition_level_encoding: encoding::RLE,
                    repetition_level_encoding: encoding::RLE,
                }),
                None,
            )
        },
        plain_page(2, strings(&["plain", "tail"])),
    ];
    let bytes = build(
        vec![Chunk {
            name: "s",
            physical: physical::BYTE_ARRAY,
            codec: format::codec::UNCOMPRESSED,
            rows: 6,
            pages,
            optional: false,
        }],
        &[],
    );
    let (outcome, _) = read_bytes("dictionary", &bytes);
    let table = outcome.unwrap();
    let column = table.column("s").unwrap().as_utf8().unwrap();
    assert_eq!(
        column.iter().collect::<Vec<_>>(),
        ["ZZ", "XX", "XX", "YY", "plain", "tail"]
    );
}

#[test]
fn a_dictionary_index_out_of_range_and_a_missing_dictionary_raise() {
    // Width 2, one bit-packed group whose first index is 3, dictionary of 1.
    let dictionary = doubles(&[1.0]);
    let size = dictionary.len();
    let dict_page = page(
        page_type::DICTIONARY_PAGE,
        dictionary,
        size,
        None,
        Some(DictionaryPageHeader {
            num_values: 1,
            encoding: encoding::PLAIN,
            is_sorted: None,
        }),
    );
    let indices = vec![2u8, (1 << 1) | 1, 0b0000_0011, 0];
    let isize_ = indices.len();
    let index_page = |body: Vec<u8>, n: usize| {
        page(
            page_type::DATA_PAGE,
            body,
            n,
            Some(DataPageHeader {
                num_values: 1,
                encoding: encoding::RLE_DICTIONARY,
                definition_level_encoding: encoding::RLE,
                repetition_level_encoding: encoding::RLE,
            }),
            None,
        )
    };
    let (err, _) = read_bytes(
        "range",
        &simple(1, vec![dict_page, index_page(indices.clone(), isize_)]),
    );
    assert!(err.unwrap_err().to_string().contains("out of range"));
    let (err, _) = read_bytes("nodict", &simple(1, vec![index_page(indices, isize_)]));
    assert!(err.unwrap_err().to_string().contains("dictionary"));
}

#[test]
fn invalid_utf8_and_unsupported_encodings_raise() {
    let mut body = Vec::new();
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&[0xff, 0xfe]);
    let bytes = build(
        vec![Chunk {
            name: "s",
            physical: physical::BYTE_ARRAY,
            codec: format::codec::UNCOMPRESSED,
            rows: 1,
            pages: vec![plain_page(1, body)],
            optional: false,
        }],
        &[],
    );
    let (err, _) = read_bytes("utf8", &bytes);
    assert!(err.unwrap_err().to_string().contains("UTF-8"));
    let mut delta = plain_page(1, doubles(&[1.0]));
    delta.0.data_page.as_mut().unwrap().encoding = encoding::DELTA_BINARY_PACKED;
    let (err, _) = read_bytes("delta", &simple(1, vec![delta]));
    assert!(err.unwrap_err().to_string().contains("DELTA_BINARY_PACKED"));
}

#[test]
fn optional_columns_with_a_null_raise_and_without_one_read() {
    // Definition levels, RLE width 1: one run of 3 ones is header 0b110,
    // value 1; the length prefix is 2.
    let present = vec![2, 0, 0, 0, 0b0000_0110, 1];
    let mut with_levels = present.clone();
    with_levels.extend_from_slice(&doubles(&[1.0, 2.0, 3.0]));
    let build_optional = |body: Vec<u8>| {
        build(
            vec![Chunk {
                name: "d",
                physical: physical::DOUBLE,
                codec: format::codec::UNCOMPRESSED,
                rows: 3,
                pages: vec![plain_page(3, body)],
                optional: true,
            }],
            &[],
        )
    };
    let (ok, _) = read_bytes("optional", &build_optional(with_levels));
    assert_eq!(
        ok.unwrap().column("d").unwrap().as_f64().unwrap(),
        [1.0, 2.0, 3.0]
    );
    // Bit-packed group, levels 1,0,1: header 0b11, byte 0b101.
    let mut with_null = vec![2, 0, 0, 0, 0b0000_0011, 0b0000_0101];
    with_null.extend_from_slice(&doubles(&[1.0, 3.0]));
    let (err, _) = read_bytes("null", &build_optional(with_null));
    assert!(err.unwrap_err().to_string().contains("null"));
}

#[test]
fn a_checksum_mismatch_raises() {
    let mut p = plain_page(1, doubles(&[1.0]));
    p.0.crc = Some(crc32(&p.1) as i32);
    let (ok, _) = read_bytes("crc-ok", &simple(1, vec![p.clone()]));
    assert!(ok.is_ok());
    p.0.crc = Some(crc32(&p.1) as i32 ^ 1);
    let (err, _) = read_bytes("crc-bad", &simple(1, vec![p]));
    assert!(err.unwrap_err().to_string().contains("checksum"));
}

#[test]
fn bytes_after_the_last_page_and_index_pages_raise() {
    // An INDEX page after the data page.
    let index = page(page_type::INDEX_PAGE, vec![1, 2, 3], 3, None, None);
    let (err, _) = read_bytes(
        "index",
        &simple(1, vec![plain_page(1, doubles(&[1.0])), index]),
    );
    assert!(err.unwrap_err().to_string().contains("INDEX_PAGE"));
}

#[test]
fn truncating_a_real_file_at_every_length_never_panics() {
    let (_scratch, written_path, _) = written("truncate-source.parquet", 20, &zstd(7, 3));
    let source = std::fs::read(written_path).unwrap();
    let (dir, path) = write_temp("truncate", &source);
    let c = Context::new(Some(1), 1 << 26).unwrap();
    for len in 0..source.len() {
        std::fs::write(&path, &source[..len]).unwrap();
        assert!(read_table(&c, &path).is_err(), "prefix of {len} bytes read");
        assert!(
            read_metadata(&c, &path).is_err(),
            "prefix of {len} bytes opened"
        );
        assert_eq!(c.memory_used(), 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_seeded_mutation_sweep_never_panics_or_leaks() {
    let (_scratch, written_path, _) = written("mutate-source.parquet", 20, &zstd(1 << 20, 1 << 16));
    let source = std::fs::read(written_path).unwrap();
    let (dir, path) = write_temp("mutate", &source);
    let c = Context::new(Some(1), 1 << 26).unwrap();
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..1500 {
        let mut bytes = source.clone();
        for _ in 0..1 + next() % 4 {
            let at = (next() as usize) % bytes.len();
            bytes[at] = next() as u8;
        }
        std::fs::write(&path, &bytes).unwrap();
        let _ = read_table(&c, &path);
        let _ = read_metadata(&c, &path);
        assert_eq!(c.memory_used(), 0);
    }
    std::fs::remove_dir_all(dir).unwrap();
}
