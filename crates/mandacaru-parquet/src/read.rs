//! File reader.
//!
//! `read_table` reads the trailer and footer, validates the footer against the
//! supported subset, reserves the output columns from the `Context` (a footer
//! that claims more rows than the budget allows fails here, before any data
//! page is touched), then streams the file one column chunk at a time: the
//! chunk bytes are read into a reserved scratch buffer, every page is
//! decompressed into a second reserved scratch buffer and decoded straight into
//! the preallocated column. The peak is the table plus one chunk plus one page.
//!
//! Supported: DATA_PAGE v1 and v2, DICTIONARY_PAGE with PLAIN fallback inside
//! one chunk, PLAIN and the two dictionary encodings, UNCOMPRESSED, SNAPPY and
//! ZSTD. Everything else raises `Error::Invalid("parquet: ...")` naming the
//! feature. A null (definition level 0, or a v2 page with `num_nulls > 0`) is
//! an error: the library has none.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::codec;
use crate::crc32::crc32;
use crate::thrift::Reader;
use crate::{column::Column, column::Table, column::Utf8Builder};
use crate::{
    format, format::encoding, format::footer_length, format::page_type, format::ColumnMetaData,
    format::DataPageHeader, format::DataPageHeaderV2, format::DictionaryPageHeader,
    format::FileMetaData, format::Leaf, format::PageHeader,
};
use crate::{hybrid::require_all_present, hybrid::skip_present_levels_v1};
use crate::{invalid, ColumnKind, Footer, MAGIC};
use crate::{
    plain::append_byte_array, plain::append_dictionary_byte_array, plain::decode_dictionary_f64,
    plain::decode_f32, plain::decode_f64, plain::scan_byte_array,
    plain::scan_dictionary_byte_array,
};
use mandacaru_math::{product, Buffer, Context, Error, Reservation, Result};

/// Encrypted-footer magic (modular encryption); a different file, not ours.
const ENCRYPTED_MAGIC: &[u8; 4] = b"PARE";
/// Largest page header the reader parses (statistics can make one long).
const MAX_PAGE_HEADER_BYTES: usize = 1 << 20;
/// Working-memory allowance of the footer parse, per footer byte.
const FOOTER_PARSE_FACTOR: usize = 8;
/// Fixed allowance on top of it, for tiny footers.
const FOOTER_PARSE_FIXED: usize = 4096;
/// Bytes charged per key-value entry on top of its text for the sorted map
/// (two `String` headers, the tree node share, allocator rounding).
const METADATA_ENTRY_BYTES: usize = 96;
/// Bytes charged per column for what is built from the schema after the
/// footer parse: the `Leaf`, the output column, the final name and column.
const COLUMN_WRAPPER_BYTES: usize = 512;

/// True when the file starts with the `PAR1` magic.
pub fn is_parquet(path: &Path) -> Result<bool> {
    let mut file = open_file(path)?;
    let mut head = [0u8; 4];
    let mut filled = 0usize;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(invalid(format!("cannot read {}: {e}", path.display()))),
        }
    }
    Ok(&head == MAGIC)
}

/// Trailer and footer only; never touches a data page.
pub fn read_metadata(ctx: &Context, path: &Path) -> Result<Footer> {
    let opened = open(ctx, path)?;
    let num_rows =
        u64::try_from(opened.meta.num_rows).map_err(|_| invalid("num_rows is negative"))?;
    Ok(Footer {
        num_rows,
        num_row_groups: opened.meta.row_groups.len(),
        created_by: opened.meta.created_by.clone().unwrap_or_default(),
        columns: opened
            .leaves
            .iter()
            .map(|leaf| (leaf.name.clone(), leaf.kind))
            .collect(),
        metadata: opened.meta.metadata_map()?,
    })
}

/// Reads a whole file into a `Table`.
pub fn read_table(ctx: &Context, path: &Path) -> Result<Table> {
    let Opened {
        file,
        meta,
        leaves,
        _memory,
        _derived,
    } = open(ctx, path)?;
    if leaves.is_empty() {
        return Err(invalid("the file has no columns"));
    }
    let rows = usize::try_from(meta.num_rows).map_err(|_| Error::Overflow)?;
    let mut outputs = Vec::with_capacity(leaves.len());
    for leaf in &leaves {
        outputs.push(match leaf.kind {
            ColumnKind::Double => Output::Double(ctx.allocate::<f64>(rows)?),
            ColumnKind::Float => Output::Float(ctx.allocate::<f32>(rows)?),
            ColumnKind::Utf8 => Output::Utf8(Utf8Builder::new(ctx, rows)?),
        });
    }
    let mut starts = Vec::with_capacity(meta.row_groups.len());
    let mut first_row = 0usize;
    for group in &meta.row_groups {
        starts.push(first_row);
        first_row += usize::try_from(group.num_rows).map_err(|_| Error::Overflow)?;
    }
    let job = Job {
        ctx,
        meta: &meta,
        leaves: &leaves,
        starts: &starts,
    };
    let workers = worker_count(ctx, &meta, leaves.len());
    if workers <= 1 {
        let mut serial = || -> Result<()> {
            let mut scratch = (Scratch::default(), Scratch::default());
            for (index, output) in outputs.iter_mut().enumerate() {
                job.column(&file, index, output, &mut scratch)?;
            }
            Ok(())
        };
        if uses_zstd(&meta) {
            // One large-stack thread for the whole read: a thread per page
            // would cost more than a small page takes to decode.
            codec::on_large_stack(serial)??;
        } else {
            serial()?;
        }
    } else {
        job.parallel(&file, &mut outputs, workers)?;
    }
    let mut columns = Vec::with_capacity(leaves.len());
    for (leaf, output) in leaves.into_iter().zip(outputs) {
        let column = match output {
            Output::Double(values) => Column::Double(values),
            Output::Float(values) => Column::Float(values),
            Output::Utf8(builder) => Column::Utf8(builder.finish(ctx)?),
        };
        columns.push((leaf.name, column));
    }
    Ok(Table {
        columns,
        metadata: meta.metadata_map()?,
    })
}

/// Whether any column chunk of the file is zstd-compressed.
fn uses_zstd(meta: &FileMetaData) -> bool {
    meta.row_groups.iter().any(|group| {
        group
            .columns
            .iter()
            .any(|chunk| chunk.meta_data.codec == format::codec::ZSTD)
    })
}

/// Says that a parse or validation failure is about the footer.
fn in_footer(error: Error) -> Error {
    match error {
        Error::Invalid(message) => Error::Invalid(match message.strip_prefix("parquet: ") {
            Some(rest) => format!("parquet: footer is invalid: {rest}"),
            None => format!("parquet: footer is invalid: {message}"),
        }),
        other => other,
    }
}

/// Fills `buffer` from byte `offset` of `file` without touching the file
/// cursor, so threads can share one handle.
#[cfg(unix)]
fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buffer, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buffer.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(file, buffer, offset) {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buffer = &mut buffer[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| invalid(format!("cannot open {}: {e}", path.display())))
}

/// A file whose trailer and footer were read, parsed and validated.
struct Opened {
    file: File,
    meta: FileMetaData,
    leaves: Vec<Leaf>,
    /// The footer parse allowance, held while the parsed footer is alive.
    _memory: Reservation,
    /// What is derived from the footer after the parse (see `derived_bytes`).
    _derived: Reservation,
}

fn open(ctx: &Context, path: &Path) -> Result<Opened> {
    let mut file = open_file(path)?;
    let file_len = file
        .metadata()
        .map_err(|e| invalid(format!("cannot stat {}: {e}", path.display())))?
        .len();
    if file_len < 12 {
        return Err(invalid("not a Parquet file (shorter than 12 bytes)"));
    }
    let mut head = [0u8; 4];
    file.read_exact(&mut head)
        .map_err(|e| invalid(format!("cannot read the file header: {e}")))?;
    if &head == ENCRYPTED_MAGIC {
        return Err(invalid("encrypted Parquet files are not supported"));
    }
    if &head != MAGIC {
        return Err(invalid("not a Parquet file (missing leading PAR1 magic)"));
    }
    let mut tail = [0u8; 8];
    file.seek(SeekFrom::End(-8))
        .and_then(|_| file.read_exact(&mut tail))
        .map_err(|e| invalid(format!("cannot read the file trailer: {e}")))?;
    if &tail[4..] == ENCRYPTED_MAGIC {
        return Err(invalid("encrypted Parquet footers are not supported"));
    }
    let footer_len = footer_length(&tail, file_len)?;
    // Footer bytes plus the allowance its parse may charge. The parser counts
    // what it allocates against this limit, so the reservation is an upper
    // bound of the real use.
    let parse_limit = footer_len
        .checked_mul(FOOTER_PARSE_FACTOR)
        .and_then(|bytes| bytes.checked_add(FOOTER_PARSE_FIXED))
        .ok_or(Error::Overflow)?;
    let mut memory = ctx.reserve(footer_len.checked_add(parse_limit).ok_or(Error::Overflow)?)?;
    let data_end = file_len - 8 - footer_len as u64;
    let mut footer = Vec::new();
    footer
        .try_reserve_exact(footer_len)
        .map_err(|_| Error::Allocation)?;
    footer.resize(footer_len, 0);
    file.seek(SeekFrom::Start(data_end))
        .and_then(|_| file.read_exact(&mut footer))
        .map_err(|e| invalid(format!("cannot read the footer: {e}")))?;
    let mut reader = Reader::with_limit(&footer, parse_limit);
    let meta = FileMetaData::read(&mut reader)
        .and_then(|meta| reader.finish().map(|()| meta))
        .map_err(in_footer)?;
    // Keep reserved only what the parsed footer holds.
    memory.shrink_to(reader.charged().min(memory.bytes()))?;
    drop(footer);
    // What is built from the parsed footer (the validated leaves, the sorted
    // metadata map, the output columns) is charged before it is built, so a
    // read never allocates more than the context allows.
    let derived = derived_bytes(&meta)?;
    let derived_memory = ctx.reserve(derived)?;
    let leaves = meta.validate(data_end).map_err(in_footer)?;
    Ok(Opened {
        file,
        meta,
        leaves,
        _memory: memory,
        _derived: derived_memory,
    })
}

/// Upper bound of the bytes `validate`, `metadata_map` and the table assembly
/// allocate from a parsed footer.
fn derived_bytes(meta: &FileMetaData) -> Result<usize> {
    let mut total = 0usize;
    for kv in &meta.key_value_metadata {
        let text = kv
            .key
            .len()
            .checked_add(kv.value.as_ref().map_or(0, String::len))
            .ok_or(Error::Overflow)?;
        total = total
            .checked_add(text)
            .and_then(|t| t.checked_add(METADATA_ENTRY_BYTES))
            .ok_or(Error::Overflow)?;
    }
    for element in meta.schema.iter().skip(1) {
        total = element
            .name
            .len()
            .checked_mul(2)
            .and_then(|t| t.checked_add(COLUMN_WRAPPER_BYTES))
            .and_then(|t| t.checked_add(total))
            .ok_or(Error::Overflow)?;
    }
    Ok(total)
}

/// Most bytes the buffers of one column worker hold at the same time, for the
/// largest chunk of the file: the chunk, its decompressed page, and the zstd
/// decoder working set (an upper bound of `codec::zstd`'s charge).
fn worker_bytes(meta: &FileMetaData) -> usize {
    let mut worst = 0u64;
    for group in &meta.row_groups {
        for chunk in &group.columns {
            let m = &chunk.meta_data;
            let compressed = u64::try_from(m.total_compressed_size).unwrap_or(0);
            let uncompressed = u64::try_from(m.total_uncompressed_size).unwrap_or(0);
            let decoder = codec::zstd::charge_bound(uncompressed).map_or(u64::MAX, |b| b as u64);
            let bytes = compressed
                .saturating_add(uncompressed)
                .saturating_add(decoder);
            worst = worst.max(bytes);
        }
    }
    usize::try_from(worst).unwrap_or(usize::MAX)
}

/// Threads that decode columns: at most `ctx.width()` and one per column,
/// and few enough that the buffers of all of them fit what the budget has
/// left (one worker always runs, as before).
fn worker_count(ctx: &Context, meta: &FileMetaData, columns: usize) -> usize {
    let wanted = ctx.width().min(columns);
    if wanted <= 1 {
        return 1;
    }
    let available = ctx.memory_limit().saturating_sub(ctx.memory_used());
    let each = worker_bytes(meta).max(1);
    (available / each).clamp(1, wanted)
}

/// What decoding the columns of one file needs.
struct Job<'a> {
    ctx: &'a Context,
    meta: &'a FileMetaData,
    leaves: &'a [Leaf],
    /// First table row of each row group.
    starts: &'a [usize],
}

impl Job<'_> {
    /// Decodes column `index` over every row group into `output`.
    fn column(
        &self,
        file: &File,
        index: usize,
        output: &mut Output,
        scratch: &mut (Scratch, Scratch),
    ) -> Result<()> {
        for (group, &first_row) in self.meta.row_groups.iter().zip(self.starts) {
            let rows = usize::try_from(group.num_rows).map_err(|_| Error::Overflow)?;
            let mut reader = ChunkReader {
                ctx: self.ctx,
                leaf: &self.leaves[index],
                meta: &group.columns[index].meta_data,
                rows,
                first_row,
                output: &mut *output,
            };
            reader.read(file, &mut scratch.0, &mut scratch.1)?;
        }
        Ok(())
    }

    /// Decodes the columns on `workers` threads that pull the next undecoded
    /// column. All threads read the one file the footer was validated against,
    /// through positional reads (no shared cursor), so a file replaced while
    /// this runs cannot mix its bytes with the old footer. Each thread has its
    /// own buffers. The error of the first failing column (in file order) is
    /// the one returned.
    fn parallel(&self, file: &File, outputs: &mut [Output], workers: usize) -> Result<()> {
        let slots: Vec<Mutex<&mut Output>> = outputs.iter_mut().map(Mutex::new).collect();
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let errors: Mutex<Vec<(usize, Error)>> = Mutex::new(Vec::new());
        let work = || {
            let mut scratch = (Scratch::default(), Scratch::default());
            while !failed.load(Ordering::Relaxed) {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(index) else { break };
                let mut output = lock(slot);
                if let Err(error) = self.column(file, index, &mut output, &mut scratch) {
                    failed.store(true, Ordering::Relaxed);
                    lock(&errors).push((index, error));
                }
            }
        };
        let outcome = std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(workers);
            for n in 0..workers {
                match codec::spawn_large(scope, &format!("mandacaru-parquet-{n}"), work) {
                    Ok(handle) => handles.push(handle),
                    // A thread that cannot start is not fatal while another runs.
                    Err(error) if handles.is_empty() => return Err(error),
                    Err(_) => break,
                }
            }
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| invalid("a column decoder failed (internal failure)"))?;
            }
            Ok(())
        });
        outcome?;
        let mut errors = errors.into_inner().unwrap_or_else(|e| e.into_inner());
        errors.sort_by_key(|(index, _)| *index);
        match errors.into_iter().next() {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The column being filled.
enum Output {
    Double(Buffer<f64>),
    Float(Buffer<f32>),
    Utf8(Utf8Builder),
}

/// A reusable byte buffer whose size is reserved from the `Context`.
#[derive(Default)]
struct Scratch {
    bytes: Vec<u8>,
    memory: Option<Reservation>,
}

impl Scratch {
    /// `n` bytes of storage, growing (and reserving the growth) when needed.
    fn ensure(&mut self, ctx: &Context, n: usize) -> Result<&mut [u8]> {
        if self.bytes.len() < n {
            if n > isize::MAX as usize {
                return Err(Error::Overflow);
            }
            // Reserve first, while the old reservation is still held.
            let memory = ctx.reserve(n)?;
            self.bytes = Vec::new();
            self.bytes
                .try_reserve_exact(n)
                .map_err(|_| Error::Allocation)?;
            self.bytes.resize(n, 0);
            self.memory = Some(memory);
        }
        Ok(&mut self.bytes[..n])
    }
}

/// A dictionary page, decoded; it lives until the end of its chunk.
enum Dictionary {
    Double {
        values: Vec<f64>,
        _memory: Reservation,
    },
    Utf8 {
        data: Vec<u8>,
        offsets: Vec<u64>,
        _memory: Reservation,
    },
}

struct ChunkReader<'a> {
    ctx: &'a Context,
    leaf: &'a Leaf,
    meta: &'a ColumnMetaData,
    /// Rows of the row group, hence values of the chunk.
    rows: usize,
    /// Row of the whole table where this chunk starts.
    first_row: usize,
    output: &'a mut Output,
}

/// A page body as stored in the chunk, with what its header says about it.
struct RawPage<'b> {
    codec_number: i32,
    body: &'b [u8],
    uncompressed: usize,
}

/// The decompressed bytes of a page body: the body itself for an uncompressed
/// chunk, `pages` otherwise.
///
/// `limit` is the most bytes the values of the page can need; a compressed
/// page that claims more is refused before any byte is decompressed, so a
/// small file cannot make the decoder produce far more than it can use.
fn payload<'b>(
    ctx: &Context,
    codec_number: i32,
    body: &'b [u8],
    uncompressed: usize,
    limit: Option<usize>,
    pages: &'b mut Scratch,
) -> Result<&'b [u8]> {
    if codec_number == format::codec::UNCOMPRESSED {
        if body.len() != uncompressed {
            return Err(invalid(format!(
                "uncompressed page holds {} bytes but its header says {uncompressed}",
                body.len()
            )));
        }
        return Ok(body);
    }
    if let Some(limit) = limit {
        if uncompressed > limit {
            return Err(invalid(format!(
                "a compressed page claims {uncompressed} uncompressed bytes where its values need at most {limit}"
            )));
        }
    }
    // The claim is checked against the body before any buffer of that size
    // exists: a few bytes of body cannot make the reader reserve and
    // zero-fill what the header says.
    let claim = codec::claim(codec_number, body, uncompressed)?;
    let output = pages.ensure(ctx, uncompressed)?;
    claim.decompress(ctx, body, output)?;
    Ok(&pages.bytes[..uncompressed])
}

/// Bytes a page can hold beyond its values: fastparquet pads with 8.
const PAGE_SLACK: usize = 64;
/// Most bytes one value takes in a page, levels or dictionary index included.
const VALUE_BYTES: usize = 16;

fn non_negative(value: i32, what: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid(format!("{what} is negative ({value})")))
}

fn unsupported_codec(number: i32) -> mandacaru_math::Error {
    invalid(format!(
        "{} is not supported; re-save the file with zstd",
        format::codec::name(number)
    ))
}

impl ChunkReader<'_> {
    fn read(&mut self, file: &File, chunk_bytes: &mut Scratch, pages: &mut Scratch) -> Result<()> {
        let codec_number = self.meta.codec;
        if !matches!(
            codec_number,
            format::codec::UNCOMPRESSED | format::codec::SNAPPY | format::codec::ZSTD
        ) {
            return Err(unsupported_codec(codec_number));
        }
        let name = &self.leaf.name;
        if self.rows == 0 {
            // An empty chunk holds no value, so nothing is read or
            // decompressed (pyarrow gives it offset 0, or an empty dictionary
            // page). The footer check already placed its range in the file.
            return Ok(());
        }
        let start = u64::try_from(self.meta.start_offset())
            .map_err(|_| invalid(format!("column {name:?} has a negative offset")))?;
        let size = usize::try_from(self.meta.total_compressed_size)
            .map_err(|_| invalid(format!("column {name:?} has a negative size")))?;
        let buffer = chunk_bytes.ensure(self.ctx, size)?;
        read_exact_at(file, buffer, start)
            .map_err(|e| invalid(format!("cannot read column {name:?}: {e}")))?;
        let chunk: &[u8] = &chunk_bytes.bytes[..size];

        let mut position = 0usize;
        let mut done = 0usize;
        let mut dictionary: Option<Dictionary> = None;
        while position < chunk.len() {
            let window = &chunk[position..chunk.len().min(position + MAX_PAGE_HEADER_BYTES)];
            let (header, header_len) = PageHeader::from_bytes(window)?;
            position += header_len;
            let compressed = non_negative(header.compressed_page_size, "compressed_page_size")?;
            let uncompressed =
                non_negative(header.uncompressed_page_size, "uncompressed_page_size")?;
            let Some(body) = position
                .checked_add(compressed)
                .and_then(|end| chunk.get(position..end))
            else {
                return Err(invalid(format!(
                    "a page of column {name:?} extends past the end of its column chunk"
                )));
            };
            position += compressed;
            if let Some(expected) = header.crc {
                if crc32(body) as i32 != expected {
                    return Err(invalid(format!(
                        "page checksum mismatch in column {name:?}"
                    )));
                }
            }
            match header.page_type {
                page_type::DICTIONARY_PAGE => {
                    let page = header.dictionary_page.as_ref().ok_or_else(|| {
                        invalid("dictionary page without a dictionary page header")
                    })?;
                    if dictionary.is_some() || done > 0 {
                        return Err(invalid(format!(
                            "column {name:?} has a dictionary page that is repeated or follows data pages"
                        )));
                    }
                    let limit = match self.leaf.kind {
                        ColumnKind::Double => {
                            non_negative(page.num_values, "dictionary num_values")?
                                .checked_mul(8)
                                .and_then(|bytes| bytes.checked_add(PAGE_SLACK))
                        }
                        ColumnKind::Float => {
                            non_negative(page.num_values, "dictionary num_values")?
                                .checked_mul(4)
                                .and_then(|bytes| bytes.checked_add(PAGE_SLACK))
                        }
                        // Checked after the scan (`load_dictionary`).
                        ColumnKind::Utf8 => None,
                    };
                    let bytes = payload(self.ctx, codec_number, body, uncompressed, limit, pages)?;
                    dictionary = Some(self.load_dictionary(page, bytes)?);
                }
                page_type::DATA_PAGE => {
                    let page = header
                        .data_page
                        .as_ref()
                        .ok_or_else(|| invalid("data page without a data page header"))?;
                    done += self.data_page_v1(
                        page,
                        RawPage {
                            codec_number,
                            body,
                            uncompressed,
                        },
                        pages,
                        done,
                        dictionary.as_ref(),
                    )?;
                }
                page_type::DATA_PAGE_V2 => {
                    let page = header
                        .data_page_v2
                        .as_ref()
                        .ok_or_else(|| invalid("data page v2 without a data page header"))?;
                    done += self.data_page_v2(
                        page,
                        RawPage {
                            codec_number,
                            body,
                            uncompressed,
                        },
                        pages,
                        done,
                        dictionary.as_ref(),
                    )?;
                }
                other => {
                    return Err(invalid(format!(
                        "{} pages are not supported",
                        page_type::name(other)
                    )))
                }
            }
        }
        if done != self.rows {
            return Err(invalid(format!(
                "column {name:?} holds {done} values in its pages but its row group has {} rows",
                self.rows
            )));
        }
        Ok(())
    }

    fn data_page_v1(
        &mut self,
        page: &DataPageHeader,
        raw: RawPage<'_>,
        pages: &mut Scratch,
        done: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<usize> {
        let RawPage {
            codec_number,
            body,
            uncompressed,
        } = raw;
        let count = self.page_count(page.num_values, done)?;
        if count == 0 {
            // No value to decode: do not decompress what claims to hold none.
            return Ok(0);
        }
        let ctx = self.ctx;
        let optional = self.leaf.optional;
        let limit = self.page_limit(page.encoding, count);
        let page_bytes = payload(ctx, codec_number, body, uncompressed, limit, pages)?;
        let values = if optional {
            if page.definition_level_encoding != encoding::RLE {
                return Err(invalid(format!(
                    "definition levels in {} are not supported",
                    encoding::name(page.definition_level_encoding)
                )));
            }
            skip_present_levels_v1(page_bytes, count)?
        } else {
            page_bytes
        };
        let at = self.first_row + done;
        decode_values(
            ctx,
            self.output,
            at,
            count,
            page.encoding,
            values,
            dictionary,
        )?;
        Ok(count)
    }

    fn data_page_v2(
        &mut self,
        page: &DataPageHeaderV2,
        raw: RawPage<'_>,
        pages: &mut Scratch,
        done: usize,
        dictionary: Option<&Dictionary>,
    ) -> Result<usize> {
        let RawPage {
            codec_number,
            body,
            uncompressed,
        } = raw;
        let count = self.page_count(page.num_values, done)?;
        if page.num_nulls != 0 {
            return Err(invalid(format!(
                "null values are not supported (a data page v2 of column {:?} reports {} nulls)",
                self.leaf.name, page.num_nulls
            )));
        }
        if page.num_rows != page.num_values {
            return Err(invalid(
                "a data page v2 of a flat column must hold one value per row",
            ));
        }
        let repetition_bytes = non_negative(
            page.repetition_levels_byte_length,
            "repetition level length",
        )?;
        let definition_bytes = non_negative(
            page.definition_levels_byte_length,
            "definition level length",
        )?;
        if repetition_bytes != 0 {
            return Err(invalid(
                "repeated columns are not supported (repetition levels found)",
            ));
        }
        if body.len() < definition_bytes || uncompressed < definition_bytes {
            return Err(invalid(
                "a data page v2 is shorter than its definition levels",
            ));
        }
        if self.leaf.optional {
            if definition_bytes == 0 && count > 0 {
                return Err(invalid(
                    "an optional column page carries no definition levels",
                ));
            }
            require_all_present(&body[..definition_bytes], count)?;
        } else if definition_bytes != 0 {
            return Err(invalid("a required column page carries definition levels"));
        }
        let values = &body[definition_bytes..];
        let values_len = uncompressed - definition_bytes;
        let ctx = self.ctx;
        let compressed = page.is_compressed && codec_number != format::codec::UNCOMPRESSED;
        if count == 0 {
            // No value to decode: do not decompress what claims to hold none.
            return Ok(0);
        }
        let limit = self.page_limit(page.encoding, count);
        let payload = payload(
            ctx,
            if compressed {
                codec_number
            } else {
                format::codec::UNCOMPRESSED
            },
            values,
            values_len,
            limit,
            pages,
        )?;
        let at = self.first_row + done;
        decode_values(
            ctx,
            self.output,
            at,
            count,
            page.encoding,
            payload,
            dictionary,
        )?;
        Ok(count)
    }

    /// Most uncompressed bytes a data page of `count` values can need, or
    /// `None` for PLAIN text, whose size has no bound but its content (the
    /// decode checks that the page holds no more than its values).
    fn page_limit(&self, page_encoding: i32, count: usize) -> Option<usize> {
        if self.leaf.kind == ColumnKind::Utf8 && page_encoding == encoding::PLAIN {
            return None;
        }
        count
            .checked_mul(VALUE_BYTES)
            .and_then(|bytes| bytes.checked_add(PAGE_SLACK))
    }

    /// Values a data page declares, checked against the rows still missing.
    fn page_count(&self, declared: i32, done: usize) -> Result<usize> {
        let count = non_negative(declared, "page num_values")?;
        if count > self.rows - done {
            return Err(invalid(format!(
                "a page of column {:?} holds {count} values but only {} rows are missing",
                self.leaf.name,
                self.rows - done
            )));
        }
        Ok(count)
    }

    fn load_dictionary(&self, page: &DictionaryPageHeader, payload: &[u8]) -> Result<Dictionary> {
        if page.encoding != encoding::PLAIN && page.encoding != encoding::PLAIN_DICTIONARY {
            return Err(invalid(format!(
                "a dictionary page in {} is not supported",
                encoding::name(page.encoding)
            )));
        }
        let entries = non_negative(page.num_values, "dictionary num_values")?;
        match self.leaf.kind {
            ColumnKind::Double => {
                let bytes = entries
                    .checked_mul(8)
                    .filter(|&bytes| bytes <= payload.len())
                    .ok_or_else(|| {
                        invalid(format!(
                            "dictionary of {entries} doubles does not fit in a page of {} bytes",
                            payload.len()
                        ))
                    })?;
                let memory = self.ctx.reserve(bytes)?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(entries)
                    .map_err(|_| Error::Allocation)?;
                values.resize(entries, 0.0);
                decode_f64(payload, &mut values)?;
                Ok(Dictionary::Double {
                    values,
                    _memory: memory,
                })
            }
            ColumnKind::Float => Err(invalid(
                "a dictionary page of FLOAT values is not supported (PLAIN FLOAT pages only)",
            )),
            ColumnKind::Utf8 => {
                // Every value needs at least its 4-byte length prefix.
                if entries > payload.len() / 4 {
                    return Err(invalid(format!(
                        "dictionary of {entries} strings does not fit in a page of {} bytes",
                        payload.len()
                    )));
                }
                let scan = scan_byte_array(payload, entries)?;
                no_surplus(payload.len(), scan.consumed)?;
                let slots = entries + 1;
                let bytes = product(&[slots, 8])?
                    .checked_add(scan.bytes)
                    .ok_or(Error::Overflow)?;
                let memory = self.ctx.reserve(bytes)?;
                let mut data = Vec::new();
                data.try_reserve_exact(scan.bytes)
                    .map_err(|_| Error::Allocation)?;
                let mut offsets = Vec::new();
                offsets
                    .try_reserve_exact(slots)
                    .map_err(|_| Error::Allocation)?;
                append_byte_array(payload, entries, &mut data, &mut offsets)?;
                Ok(Dictionary::Utf8 {
                    data,
                    offsets,
                    _memory: memory,
                })
            }
        }
    }
}

/// Refuses a page that holds more than `PAGE_SLACK` bytes beyond the values it
/// declares: a decompressed page that is mostly unused is a lying size.
fn no_surplus(page_len: usize, consumed: usize) -> Result<()> {
    if page_len.saturating_sub(consumed) > PAGE_SLACK {
        return Err(invalid(format!(
            "a text page holds {page_len} bytes but its values end at byte {consumed}"
        )));
    }
    Ok(())
}

/// Decode `count` values of one page into rows `at..at + count` of `output`.
fn decode_values(
    ctx: &Context,
    output: &mut Output,
    at: usize,
    count: usize,
    page_encoding: i32,
    payload: &[u8],
    dictionary: Option<&Dictionary>,
) -> Result<()> {
    let dictionary_encoded =
        page_encoding == encoding::PLAIN_DICTIONARY || page_encoding == encoding::RLE_DICTIONARY;
    if page_encoding != encoding::PLAIN && !dictionary_encoded {
        return Err(invalid(format!(
            "the {} encoding is not supported (PLAIN and dictionary encodings only)",
            encoding::name(page_encoding)
        )));
    }
    match output {
        Output::Double(buffer) => {
            let slot = buffer
                .as_mut_slice()
                .get_mut(at..at + count)
                .ok_or_else(|| invalid("page values extend past the column"))?;
            if !dictionary_encoded {
                decode_f64(payload, slot)?;
            } else {
                let Some(Dictionary::Double { values, .. }) = dictionary else {
                    return Err(invalid(
                        "a dictionary-encoded page has no dictionary page before it",
                    ));
                };
                decode_dictionary_f64(payload, values, slot)?;
            }
        }
        Output::Float(buffer) => {
            if dictionary_encoded {
                return Err(invalid(
                    "a dictionary-encoded page of FLOAT values is not supported (PLAIN FLOAT pages only)",
                ));
            }
            let slot = buffer
                .as_mut_slice()
                .get_mut(at..at + count)
                .ok_or_else(|| invalid("page values extend past the column"))?;
            decode_f32(payload, slot)?;
        }
        Output::Utf8(builder) => {
            if builder.len() != at {
                return Err(invalid("string pages arrived out of order"));
            }
            if !dictionary_encoded {
                let scan = scan_byte_array(payload, count)?;
                no_surplus(payload.len(), scan.consumed)?;
                builder.reserve_data(ctx, scan.bytes)?;
                let (data, offsets) = builder.vectors();
                append_byte_array(payload, count, data, offsets)?;
            } else {
                let Some(Dictionary::Utf8 { data, offsets, .. }) = dictionary else {
                    return Err(invalid(
                        "a dictionary-encoded page has no dictionary page before it",
                    ));
                };
                let bytes = scan_dictionary_byte_array(payload, count, data, offsets)?;
                builder.reserve_data(ctx, bytes)?;
                let (out_data, out_offsets) = builder.vectors();
                append_dictionary_byte_array(payload, count, data, offsets, out_data, out_offsets)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
