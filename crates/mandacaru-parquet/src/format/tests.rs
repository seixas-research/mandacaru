use super::*;
use crate::thrift::parse_memory_bound;

fn chunk(name: &str, ty: i32, rows: i64, offset: i64, size: i64) -> ColumnChunk {
    ColumnChunk {
        file_path: None,
        file_offset: offset + size,
        meta_data: ColumnMetaData {
            physical_type: ty,
            encodings: vec![encoding::PLAIN, encoding::RLE],
            path_in_schema: vec![name.to_owned()],
            codec: codec::ZSTD,
            num_values: rows,
            total_uncompressed_size: size * 2,
            total_compressed_size: size,
            key_value_metadata: vec![],
            data_page_offset: offset,
            index_page_offset: None,
            dictionary_page_offset: None,
        },
    }
}

fn sample() -> FileMetaData {
    FileMetaData {
        version: 1,
        schema: vec![
            SchemaElement::root(2).unwrap(),
            SchemaElement::leaf("pauli", physical::BYTE_ARRAY, true),
            SchemaElement::leaf("real", physical::DOUBLE, false),
        ],
        num_rows: 30,
        row_groups: vec![
            RowGroup {
                columns: vec![
                    chunk("pauli", physical::BYTE_ARRAY, 20, 4, 100),
                    chunk("real", physical::DOUBLE, 20, 104, 160),
                ],
                total_byte_size: 520,
                num_rows: 20,
            },
            RowGroup {
                columns: vec![
                    chunk("pauli", physical::BYTE_ARRAY, 10, 264, 50),
                    chunk("real", physical::DOUBLE, 10, 314, 80),
                ],
                total_byte_size: 260,
                num_rows: 10,
            },
        ],
        key_value_metadata: vec![
            KeyValue {
                key: "mandacaru.format".into(),
                value: Some("hamiltonian".into()),
            },
            KeyValue {
                key: "mandacaru.metadata".into(),
                value: Some("{\"a\":[1,1]}".into()),
            },
            KeyValue {
                key: "empty".into(),
                value: None,
            },
        ],
        created_by: Some("mandacaru-parquet 1".into()),
    }
}

#[test]
fn file_metadata_round_trips() {
    let meta = sample();
    let bytes = meta.to_bytes().unwrap();
    assert_eq!(FileMetaData::from_bytes(&bytes).unwrap(), meta);
    // Writing again gives the same bytes.
    assert_eq!(
        FileMetaData::from_bytes(&bytes)
            .unwrap()
            .to_bytes()
            .unwrap(),
        bytes
    );
}

#[test]
fn every_truncation_of_an_encoded_footer_is_an_error() {
    let bytes = sample().to_bytes().unwrap();
    for len in 0..bytes.len() {
        assert!(
            FileMetaData::from_bytes(&bytes[..len]).is_err(),
            "footer prefix of {len} bytes parsed"
        );
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(FileMetaData::from_bytes(&extra).is_err());
}

#[test]
fn every_truncation_of_an_encoded_page_header_is_an_error() {
    for header in page_headers() {
        let bytes = header.to_bytes().unwrap();
        for len in 0..bytes.len() {
            assert!(PageHeader::from_bytes(&bytes[..len]).is_err());
        }
    }
}

fn page_headers() -> Vec<PageHeader> {
    vec![
        PageHeader {
            page_type: page_type::DATA_PAGE,
            uncompressed_page_size: 800,
            compressed_page_size: 321,
            crc: Some(-12345),
            data_page: Some(DataPageHeader {
                num_values: 100,
                encoding: encoding::PLAIN,
                definition_level_encoding: encoding::RLE,
                repetition_level_encoding: encoding::RLE,
            }),
            dictionary_page: None,
            data_page_v2: None,
        },
        PageHeader {
            page_type: page_type::DICTIONARY_PAGE,
            uncompressed_page_size: 64,
            compressed_page_size: 64,
            crc: None,
            data_page: None,
            dictionary_page: Some(DictionaryPageHeader {
                num_values: 8,
                encoding: encoding::PLAIN_DICTIONARY,
                is_sorted: Some(true),
            }),
            data_page_v2: None,
        },
        PageHeader {
            page_type: page_type::DATA_PAGE_V2,
            uncompressed_page_size: 10,
            compressed_page_size: 9,
            crc: None,
            data_page: None,
            dictionary_page: None,
            data_page_v2: Some(DataPageHeaderV2 {
                num_values: 5,
                num_nulls: 0,
                num_rows: 5,
                encoding: encoding::RLE_DICTIONARY,
                definition_levels_byte_length: 0,
                repetition_levels_byte_length: 0,
                is_compressed: false,
            }),
        },
        PageHeader {
            page_type: page_type::INDEX_PAGE,
            uncompressed_page_size: 0,
            compressed_page_size: 0,
            crc: None,
            data_page: None,
            dictionary_page: None,
            data_page_v2: None,
        },
    ]
}

#[test]
fn page_headers_round_trip_and_report_their_length() {
    for header in page_headers() {
        let mut bytes = header.to_bytes().unwrap();
        let len = bytes.len();
        bytes.extend_from_slice(b"page body follows");
        let (back, used) = PageHeader::from_bytes(&bytes).unwrap();
        assert_eq!(back, header);
        assert_eq!(used, len);
    }
}

#[test]
fn v2_is_compressed_defaults_to_true() {
    let mut w = Writer::new();
    w.struct_begin();
    for (id, v) in [(1, 5), (2, 0), (3, 5), (4, 0), (5, 0), (6, 0)] {
        w.field_i32(id, v).unwrap();
    }
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    let header = DataPageHeaderV2::read(&mut Reader::new(&bytes)).unwrap();
    assert!(header.is_compressed);
}

#[test]
fn unknown_fields_are_skipped_at_any_depth() {
    // Footer with extra fields (statistics-like nested structs, a list of
    // structs, a high field id) inserted between known fields.
    let meta = sample();
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i32(1, meta.version).unwrap();
    w.field(2, Type::List).unwrap();
    w.list_header(Type::Struct, meta.schema.len());
    for (i, s) in meta.schema.iter().enumerate() {
        // Re-encode each element with an unknown trailing field.
        w.struct_begin();
        if let Some(v) = s.physical_type {
            w.field_i32(1, v).unwrap();
        }
        if let Some(v) = s.repetition {
            w.field_i32(3, v).unwrap();
        }
        w.field_string(4, &s.name).unwrap();
        if let Some(v) = s.num_children {
            w.field_i32(5, v).unwrap();
        }
        if let Some(v) = s.converted_type {
            w.field_i32(6, v).unwrap();
        }
        if s.logical_string {
            w.field(10, Type::Struct).unwrap();
            w.struct_begin();
            w.field(1, Type::Struct).unwrap();
            w.struct_begin();
            w.struct_end().unwrap();
            w.struct_end().unwrap();
        }
        w.field(99, Type::List).unwrap();
        w.list_header(Type::Struct, 1 + i);
        for _ in 0..=i {
            w.struct_begin();
            w.field(1, Type::Map).unwrap();
            w.map_header(Type::Binary, Type::Double, 1);
            w.string("k");
            w.double(0.5);
            w.struct_end().unwrap();
        }
        w.struct_end().unwrap();
    }
    w.field_i64(3, meta.num_rows).unwrap();
    w.field(4, Type::List).unwrap();
    w.list_header(Type::Struct, 0);
    w.field_string(6, "x").unwrap();
    w.field_i64(300, 1).unwrap();
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    let back = FileMetaData::from_bytes(&bytes).unwrap();
    assert_eq!(back.schema, meta.schema);
    assert_eq!(back.created_by.as_deref(), Some("x"));
    assert!(back.row_groups.is_empty());
}

#[test]
fn missing_required_fields_are_errors() {
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i32(1, 1).unwrap();
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    let e = FileMetaData::from_bytes(&bytes).unwrap_err().to_string();
    assert!(e.contains("schema"), "{e}");
    // A schema element without a name.
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i32(1, 5).unwrap();
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    assert!(SchemaElement::read(&mut Reader::new(&bytes)).is_err());
}

#[test]
fn validation_accepts_the_sample_and_returns_the_leaves() {
    let leaves = sample().validate(10_000).unwrap();
    assert_eq!(leaves.len(), 2);
    assert_eq!(leaves[0].name, "pauli");
    assert_eq!(leaves[0].kind, ColumnKind::Utf8);
    assert_eq!(leaves[1].kind, ColumnKind::Double);
    assert!(!leaves[1].optional);
}

#[test]
fn an_empty_table_validates_with_zero_or_one_empty_row_group() {
    let mut meta = sample();
    meta.num_rows = 0;
    meta.row_groups.clear();
    assert!(meta.validate(100).is_ok());
    meta.row_groups = vec![RowGroup {
        columns: vec![
            chunk("pauli", physical::BYTE_ARRAY, 0, 4, 0),
            chunk("real", physical::DOUBLE, 0, 4, 0),
        ],
        total_byte_size: 0,
        num_rows: 0,
    }];
    assert!(meta.validate(100).is_ok());
}

fn rejects(mutate: impl FnOnce(&mut FileMetaData), needle: &str) {
    let mut meta = sample();
    mutate(&mut meta);
    let message = meta.validate(10_000).unwrap_err().to_string();
    assert!(message.starts_with("parquet: "), "{message}");
    assert!(message.contains(needle), "{message:?} lacks {needle:?}");
}

#[test]
fn validation_names_every_unsupported_feature() {
    rejects(|m| m.version = 7, "version");
    rejects(
        |m| m.schema[2].repetition = Some(repetition::REPEATED),
        "REPEATED",
    );
    rejects(
        |m| m.schema[2].physical_type = Some(physical::INT32),
        "INT32",
    );
    rejects(
        |m| m.schema[1].physical_type = Some(physical::FIXED_LEN_BYTE_ARRAY),
        "FIXED_LEN_BYTE_ARRAY",
    );
    rejects(|m| m.schema[1].num_children = Some(2), "nested");
    rejects(|m| m.schema[0].num_children = Some(1), "nested");
    rejects(
        |m| m.schema[0].physical_type = Some(physical::DOUBLE),
        "group",
    );
    rejects(|m| m.schema[2].name = "pauli".into(), "repeated");
    rejects(
        |m| m.row_groups[0].columns[0].file_path = Some("other.parquet".into()),
        "file_path",
    );
    rejects(
        |m| m.row_groups[0].columns[1].meta_data.num_values = 19,
        "values",
    );
    rejects(|m| m.num_rows = 31, "num_rows");
    rejects(|m| m.num_rows = -1, "negative");
    rejects(
        |m| m.row_groups[1].columns.pop().map(|_| ()).unwrap(),
        "column chunks",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.path_in_schema = vec!["x".into()],
        "path",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.physical_type = physical::DOUBLE,
        "type",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.data_page_offset = 2,
        "header",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.total_compressed_size = 1 << 40,
        "past the data area",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.data_page_offset = i64::MAX,
        "past the data area",
    );
    rejects(
        |m| m.row_groups[0].columns[0].meta_data.total_compressed_size = -5,
        "negative",
    );
    rejects(|m| m.row_groups[0].num_rows = -1, "negative");
}

#[test]
fn a_dictionary_offset_before_the_data_offset_starts_the_chunk() {
    let mut meta = sample();
    let m = &mut meta.row_groups[0].columns[0].meta_data;
    m.dictionary_page_offset = Some(4);
    m.data_page_offset = 60;
    assert_eq!(m.start_offset(), 4);
    // A dictionary offset of 0 means "absent" in old writers.
    m.dictionary_page_offset = Some(0);
    assert_eq!(m.start_offset(), 60);
}

#[test]
fn a_zero_row_chunk_with_only_a_dictionary_page_starts_at_the_dictionary() {
    let mut meta = sample();
    let m = &mut meta.row_groups[0].columns[0].meta_data;
    m.dictionary_page_offset = Some(4);
    m.data_page_offset = 0;
    assert_eq!(m.start_offset(), 4);
}

#[test]
fn encrypted_footers_and_chunks_are_rejected_by_name() {
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i32(1, 1).unwrap();
    w.field(2, Type::List).unwrap();
    w.list_header(Type::Struct, 0);
    w.field_i64(3, 0).unwrap();
    w.field(4, Type::List).unwrap();
    w.list_header(Type::Struct, 0);
    w.field(8, Type::Struct).unwrap();
    w.struct_begin();
    w.struct_end().unwrap();
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    let e = FileMetaData::from_bytes(&bytes).unwrap_err().to_string();
    assert!(e.contains("encrypted"), "{e}");
    // A chunk with no metadata.
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i64(2, 0).unwrap();
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    let e = ColumnChunk::read(&mut Reader::new(&bytes))
        .unwrap_err()
        .to_string();
    assert!(e.contains("no metadata"), "{e}");
}

#[test]
fn metadata_map_is_sorted_and_rejects_repeated_keys() {
    let map = sample().metadata_map().unwrap();
    assert_eq!(
        map.keys().cloned().collect::<Vec<_>>(),
        vec!["empty", "mandacaru.format", "mandacaru.metadata"]
    );
    assert_eq!(map["empty"], "");
    let mut meta = sample();
    meta.key_value_metadata.push(KeyValue {
        key: "empty".into(),
        value: None,
    });
    assert!(meta.metadata_map().is_err());
}

#[test]
fn trailer_checks() {
    let mut tail = 100u32.to_le_bytes().to_vec();
    tail.extend_from_slice(b"PAR1");
    assert_eq!(footer_length(&tail, 1000).unwrap(), 100);
    assert!(footer_length(&tail, 111).is_err()); // 100 + 12 > 111
    assert_eq!(footer_length(&tail, 112).unwrap(), 100);
    let mut bad = tail.clone();
    bad[7] = b'E'; // PARE
    assert!(footer_length(&bad, 1000).is_err());
    let mut huge = (MAX_FOOTER_BYTES as u32 + 1).to_le_bytes().to_vec();
    huge.extend_from_slice(b"PAR1");
    assert!(footer_length(&huge, u64::MAX).is_err());
    let mut max = (MAX_FOOTER_BYTES as u32).to_le_bytes().to_vec();
    max.extend_from_slice(b"PAR1");
    assert!(footer_length(&max, 1 << 30).is_ok());
    let mut lie = u32::MAX.to_le_bytes().to_vec();
    lie.extend_from_slice(b"PAR1");
    assert!(footer_length(&lie, 1000).is_err());
    assert!(footer_length(&tail[..7], 1000).is_err());
    assert!(footer_length(&tail, 4).is_err());
}

#[test]
fn footer_expansion_stays_inside_the_memory_bound() {
    // Many minimal column chunks: the bound must cover their in-memory size
    // without refusing a legitimate footer.
    let mut meta = sample();
    meta.schema.truncate(2);
    meta.schema[0] = SchemaElement::root(1).unwrap();
    meta.num_rows = 0;
    meta.row_groups = (0..2000)
        .map(|_| RowGroup {
            columns: vec![chunk("pauli", physical::BYTE_ARRAY, 0, 4, 0)],
            total_byte_size: 0,
            num_rows: 0,
        })
        .collect();
    let bytes = meta.to_bytes().unwrap();
    let mut r = Reader::new(&bytes);
    FileMetaData::read(&mut r).unwrap();
    assert!(r.charged() <= parse_memory_bound(bytes.len()));
    // The same bytes under a tiny bound are refused instead of allocated.
    let mut small = Reader::with_limit(&bytes, bytes.len());
    assert!(FileMetaData::read(&mut small).is_err());
}

#[test]
fn a_hostile_footer_of_empty_chunks_is_refused() {
    // A list of 100k one-byte row groups claims far more memory than its size.
    let mut w = Writer::new();
    w.struct_begin();
    w.field_i32(1, 1).unwrap();
    w.field(2, Type::List).unwrap();
    w.list_header(Type::Struct, 0);
    w.field_i64(3, 0).unwrap();
    w.field(4, Type::List).unwrap();
    w.list_header(Type::Struct, 100_000);
    for _ in 0..100_000 {
        w.struct_begin();
        w.struct_end().unwrap();
    }
    w.struct_end().unwrap();
    let bytes = w.finish().unwrap();
    assert!(FileMetaData::from_bytes(&bytes).is_err());
}

/// Parse the real footer of every `.parquet` file under `MANDACARU_PAW_PATH`
/// (and `MANDACARU_UPAW_PATH` when set). Skipped when neither is set.
#[test]
fn real_library_footers_parse_and_validate() {
    use std::io::{Read, Seek, SeekFrom};
    let mut roots = Vec::new();
    for var in ["MANDACARU_PAW_PATH", "MANDACARU_UPAW_PATH"] {
        if let Ok(dir) = std::env::var(var) {
            roots.push(std::path::PathBuf::from(dir));
        }
    }
    // Repo file: the Hamiltonian cache example.
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    roots.push(repo.join("examples/hamiltonian_cache/data"));
    if roots.iter().all(|r| !r.exists()) {
        eprintln!("skipped: no Parquet files found");
        return;
    }
    let mut files = Vec::new();
    let mut stack = roots;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                files.push(path);
            }
        }
    }
    files.sort();
    let (mut ok, mut chunks) = (0usize, 0usize);
    for path in &files {
        let mut f = std::fs::File::open(path).unwrap();
        let len = f.metadata().unwrap().len();
        let mut tail = [0u8; 8];
        f.seek(SeekFrom::Start(len - 8)).unwrap();
        f.read_exact(&mut tail).unwrap();
        let footer_len = footer_length(&tail, len).unwrap();
        let mut footer = vec![0u8; footer_len];
        f.seek(SeekFrom::Start(len - 8 - footer_len as u64))
            .unwrap();
        f.read_exact(&mut footer).unwrap();
        let meta =
            FileMetaData::from_bytes(&footer).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let leaves = meta
            .validate(len - 8 - footer_len as u64)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        chunks += meta.row_groups.len() * leaves.len();
        ok += 1;
    }
    eprintln!("parsed and validated {ok} footers, {chunks} column chunks");
}
