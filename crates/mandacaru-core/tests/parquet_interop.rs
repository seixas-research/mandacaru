//! Interoperability: files written here have exactly the layout other readers (pyarrow,
//! fastparquet, pandas, DuckDB) depend on, checked by an independent walk of the Thrift bytes.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use mandacaru_math::Context;
use mandacaru_parquet::{
    format, format::codec as codec_id, format::encoding, format::page_type, format::physical,
    format::repetition, format::FileMetaData, format::PageHeader, read_table, write_table, Codec,
    Column, Table, Utf8Column, WriteOptions, CREATED_BY, MAGIC,
};

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

static SERIAL: AtomicUsize = AtomicUsize::new(0);

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "mandacaru-parquet-interop-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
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
    Context::new(Some(1), 1 << 30).unwrap()
}

// ---------------------------------------------------------------------------
// The layout of the files this crate writes.
// ---------------------------------------------------------------------------

/// A minimal, independent walk of the Thrift compact protocol. It checks that
/// every struct's field ids strictly ascend (an out-of-order id broke a
/// foreign reader once) and returns the position after the value.
struct Walker<'a> {
    bytes: &'a [u8],
    at: usize,
    structs: usize,
    fields: usize,
}

impl Walker<'_> {
    fn byte(&mut self) -> u8 {
        let b = self.bytes[self.at];
        self.at += 1;
        b
    }

    fn varint(&mut self) -> u64 {
        let mut value = 0u64;
        let mut shift = 0;
        loop {
            let b = self.byte();
            value |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return value;
            }
            shift += 7;
            assert!(shift < 70, "varint too long");
        }
    }

    fn value(&mut self, ty: u8) {
        match ty {
            1 | 2 => {} // booleans live in the field header
            3 => self.at += 1,
            4..=6 => {
                self.varint();
            }
            7 => self.at += 8,
            8 => {
                let n = self.varint() as usize;
                self.at += n;
            }
            9 | 10 => {
                let header = self.byte();
                let mut n = usize::from(header >> 4);
                if n == 15 {
                    n = self.varint() as usize;
                }
                let element = header & 0x0f;
                for _ in 0..n {
                    if element == 1 || element == 2 {
                        self.at += 1; // a boolean element is a byte
                    } else {
                        self.value(element);
                    }
                }
            }
            11 => {
                let n = self.varint() as usize;
                if n > 0 {
                    let types = self.byte();
                    for _ in 0..n {
                        self.value(types >> 4);
                        self.value(types & 0x0f);
                    }
                }
            }
            12 => self.strict_struct(),
            other => panic!("unknown Thrift type {other}"),
        }
    }

    fn strict_struct(&mut self) {
        self.structs += 1;
        let mut last = 0i64;
        loop {
            let header = self.byte();
            if header == 0 {
                return;
            }
            let delta = i64::from(header >> 4);
            let ty = header & 0x0f;
            let id = if delta == 0 {
                let zigzag = self.varint();
                ((zigzag >> 1) as i64) ^ -((zigzag & 1) as i64)
            } else {
                last + delta
            };
            assert!(id > last, "field id {id} does not ascend after {last}");
            last = id;
            self.fields += 1;
            self.value(ty);
        }
    }
}

/// Splits a file into its body, footer bytes and checks the frame.
fn frame(bytes: &[u8]) -> (&[u8], usize) {
    assert_eq!(&bytes[..4], MAGIC);
    assert_eq!(&bytes[bytes.len() - 4..], MAGIC);
    let n = bytes.len();
    let footer_len = u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap()) as usize;
    (&bytes[n - 8 - footer_len..n - 8], n - 8 - footer_len)
}

fn utf8(strings: &[String]) -> Column {
    let ctx = context();
    Column::Utf8(Utf8Column::from_strs(&ctx, strings).unwrap())
}

fn layout_table(ctx: &Context, rows: usize) -> Table {
    let d: Vec<f64> = (0..rows).map(|i| (i % 97) as f64 * 0.5).collect();
    let e: Vec<f64> = (0..rows).map(|i| -(i as f64)).collect();
    let s: Vec<String> = (0..rows).map(|i| format!("IXYZ{}", i % 13)).collect();
    Table {
        columns: vec![
            ("pauli".to_owned(), utf8(&s)),
            (
                "real".to_owned(),
                Column::Double(ctx.copy_slice(&d).unwrap()),
            ),
            (
                "imag".to_owned(),
                Column::Double(ctx.copy_slice(&e).unwrap()),
            ),
        ],
        metadata: BTreeMap::from([
            ("mandacaru.version".to_owned(), "1".to_owned()),
            ("mandacaru.format".to_owned(), "x".to_owned()),
            ("a".to_owned(), "b".to_owned()),
        ]),
    }
}

#[test]
fn written_files_have_the_layout_other_readers_depend_on() {
    let ctx = context();
    let dir = Directory::new();
    let rows = 200_000usize;
    let table = layout_table(&ctx, rows);
    for codec in [Codec::Zstd, Codec::Uncompressed] {
        for (row_group_rows, page_rows) in [(1usize << 20, 1usize << 16), (150_000, 40_000)] {
            let path = dir.file("layout.parquet");
            write_table(
                &ctx,
                &path,
                &table,
                &WriteOptions {
                    codec,
                    row_group_rows,
                    page_rows,
                },
            )
            .unwrap();
            let bytes = fs::read(&path).unwrap();
            let (footer_bytes, footer_start) = frame(&bytes);

            // The independent walk: ascending ids in the footer and in every page header.
            let mut walker = Walker {
                bytes: footer_bytes,
                at: 0,
                structs: 0,
                fields: 0,
            };
            walker.strict_struct();
            assert_eq!(
                walker.at,
                footer_bytes.len(),
                "trailing bytes in the footer"
            );
            assert!(walker.structs > 10 && walker.fields > 30);

            let meta = FileMetaData::from_bytes(footer_bytes).unwrap();
            assert_eq!(meta.version, 1);
            assert_eq!(meta.created_by.as_deref(), Some(CREATED_BY));
            assert_eq!(meta.num_rows as usize, rows);

            // Schema: a root group and REQUIRED leaves.
            let root = &meta.schema[0];
            assert_eq!(root.name, "schema");
            assert_eq!(root.physical_type, None);
            assert_eq!(root.repetition, None);
            assert_eq!(root.num_children, Some(3));
            assert_eq!(meta.schema.len(), 4);
            for (leaf, (name, physical_type, text)) in meta.schema[1..].iter().zip([
                ("pauli", physical::BYTE_ARRAY, true),
                ("real", physical::DOUBLE, false),
                ("imag", physical::DOUBLE, false),
            ]) {
                assert_eq!(leaf.name, name);
                assert_eq!(leaf.physical_type, Some(physical_type));
                assert_eq!(leaf.repetition, Some(repetition::REQUIRED), "{name}");
                assert_eq!(leaf.type_length, None, "{name}: no type_length");
                assert_eq!(leaf.num_children, None);
                // Without both annotations pyarrow reads binary, DuckDB a BLOB.
                assert_eq!(
                    leaf.converted_type,
                    text.then_some(format::CONVERTED_UTF8),
                    "{name}"
                );
                assert_eq!(leaf.logical_string, text, "{name}");
            }

            // Key-value metadata: sorted, and nothing a foreign writer would add.
            let keys: Vec<&str> = meta
                .key_value_metadata
                .iter()
                .map(|kv| kv.key.as_str())
                .collect();
            assert_eq!(keys, ["a", "mandacaru.format", "mandacaru.version"]);
            assert!(meta.key_value_metadata.iter().all(|kv| kv.value.is_some()));

            // Row groups, chunks and pages.
            assert_eq!(meta.row_groups.len(), rows.div_ceil(row_group_rows));
            let mut total_rows = 0i64;
            for group in &meta.row_groups {
                assert!(group.num_rows as usize <= row_group_rows);
                total_rows += group.num_rows;
                assert_eq!(group.columns.len(), 3);
                let mut group_bytes = 0i64;
                for chunk in &group.columns {
                    let m = &chunk.meta_data;
                    assert!(chunk.file_path.is_none());
                    assert_eq!(m.num_values, group.num_rows);
                    assert!(m.dictionary_page_offset.is_none() && m.index_page_offset.is_none());
                    assert_eq!(m.data_page_offset, m.start_offset());
                    assert!(
                        m.codec == codec_id::UNCOMPRESSED
                            || (m.codec == codec_id::ZSTD && codec == Codec::Zstd)
                    );
                    assert_eq!(m.encodings, vec![encoding::PLAIN], "PLAIN only, no levels");
                    assert!(m.key_value_metadata.is_empty());
                    let (mut at, end) = (
                        m.start_offset() as usize,
                        m.start_offset() as usize + m.total_compressed_size as usize,
                    );
                    assert!(end <= footer_start);
                    let (mut values, mut compressed, mut uncompressed) = (0i64, 0i64, 0i64);
                    let mut page_count = 0;
                    while at < end {
                        let (header, header_len) = PageHeader::from_bytes(&bytes[at..end]).unwrap();
                        // A page header is a Thrift struct too.
                        let mut walker = Walker {
                            bytes: &bytes[at..at + header_len],
                            at: 0,
                            structs: 0,
                            fields: 0,
                        };
                        walker.strict_struct();
                        assert_eq!(walker.at, header_len);
                        assert_eq!(header.page_type, page_type::DATA_PAGE, "v1 data pages only");
                        assert!(header.dictionary_page.is_none() && header.data_page_v2.is_none());
                        let body_start = at + header_len;
                        let body_end = body_start + header.compressed_page_size as usize;
                        assert_eq!(
                            header.crc,
                            Some(
                                mandacaru_parquet::crc32::crc32(&bytes[body_start..body_end])
                                    as i32
                            ),
                            "every page carries the CRC32 of its stored body"
                        );
                        let data = header.data_page.unwrap();
                        assert_eq!(data.encoding, encoding::PLAIN);
                        assert!(data.num_values as usize <= page_rows);
                        assert!(data.num_values > 0);
                        values += i64::from(data.num_values);
                        compressed += (header_len + header.compressed_page_size as usize) as i64;
                        uncompressed +=
                            (header_len + header.uncompressed_page_size as usize) as i64;
                        if m.codec == codec_id::UNCOMPRESSED {
                            assert_eq!(header.compressed_page_size, header.uncompressed_page_size);
                        }
                        at += header_len + header.compressed_page_size as usize;
                        page_count += 1;
                    }
                    assert_eq!(at, end, "the pages fill the chunk exactly");
                    assert_eq!(values, m.num_values);
                    assert_eq!(compressed, m.total_compressed_size);
                    assert_eq!(uncompressed, m.total_uncompressed_size);
                    assert_eq!(page_count, (m.num_values as usize).div_ceil(page_rows));
                    group_bytes += m.total_uncompressed_size;
                }
                assert_eq!(group.total_byte_size, group_bytes);
            }
            assert_eq!(total_rows as usize, rows);
            // The first chunk starts right after the magic; chunks follow each other.
            let first = &meta.row_groups[0].columns[0].meta_data;
            assert_eq!(first.start_offset(), 4);
            let mut expected_start = 4i64;
            for group in &meta.row_groups {
                for chunk in &group.columns {
                    assert_eq!(chunk.meta_data.start_offset(), expected_start);
                    expected_start += chunk.meta_data.total_compressed_size;
                }
            }
            assert_eq!(
                expected_start as usize, footer_start,
                "no gap before the footer"
            );
            assert_eq!(read_table(&ctx, &path).unwrap().num_rows(), rows);
        }
    }
    drop(table);
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_chunk_that_does_not_shrink_is_stored_uncompressed_and_still_reads() {
    let ctx = context();
    let dir = Directory::new();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let noise: Vec<f64> = (0..3000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from_bits(state)
        })
        .collect();
    let table = Table {
        columns: vec![(
            "noise".to_owned(),
            Column::Double(ctx.copy_slice(&noise).unwrap()),
        )],
        metadata: BTreeMap::new(),
    };
    let path = dir.file("noise.parquet");
    write_table(&ctx, &path, &table, &WriteOptions::default()).unwrap();
    let bytes = fs::read(&path).unwrap();
    let (footer_bytes, _) = frame(&bytes);
    let meta = FileMetaData::from_bytes(footer_bytes).unwrap();
    let chunk = &meta.row_groups[0].columns[0].meta_data;
    assert_eq!(
        chunk.codec,
        codec_id::UNCOMPRESSED,
        "incompressible data stays raw"
    );
    let back = read_table(&ctx, &path).unwrap();
    assert_eq!(
        back.column("noise").unwrap().as_f64().unwrap().len(),
        noise.len()
    );
    for (a, b) in back
        .column("noise")
        .unwrap()
        .as_f64()
        .unwrap()
        .iter()
        .zip(&noise)
    {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
