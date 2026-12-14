//! The container file of a calculation's state: named, typed lists of numbers written with their
//! exact bits, the identity of what wrote them, and the schedule of writes and resumes.
//!
//! One container serves every file that must stop and continue (a self-consistent run's loop
//! checkpoint) or be read again later (a converged state). **Layout** (version 2, all integers
//! little-endian `u64`): the magic `MNDSCF02`, the format version, the kind of calculation, the
//! identity (named digests: the system, the method, the option set, the PAW datasets), then the
//! sections, each a name, a type, a count and its words; then the **manifest** (every section's
//! name, type, count and the byte offset of its words, so a reader goes straight to one), the
//! offset of the manifest, and the **trailer**: the SHA-256 (64 lowercase hex characters) of every
//! byte before it.
//!
//! A section is `Real` (floating-point numbers in the width of the file: eight bytes, or four
//! for a float32 file, the precision recorded in the identity) or `Index` (integers, always eight
//! bytes). Numbers are stored as their bits, never as text, so a reader holds the very numbers
//! the writer held. A file is replaced atomically ([`crate::files::atomic_write`]): a kill during
//! a write leaves the previous complete file.
//!
//! The reader is the reader of an external file: it streams the whole file through the SHA-256
//! first (in a fixed buffer) and refuses a file whose trailer disagrees, bounds every size the
//! file declares by the bytes the file has, checks the manifest against the file (the sections
//! lie in order inside the file and overlap neither each other nor the manifest), reserves a
//! section from the [`Context`] before allocating it, and refuses by name a file of another kind,
//! of another format version, of another calculation, or a section of another type. A file of the
//! first format (`MNDSCF01`, the loop checkpoints written before the container had a trailer) is
//! read as it always was by a reader that names the identity it was written with
//! ([`Reader::open_either`]): it has no manifest and no trailer, so its sections are found by
//! reading through it, its sizes are bounded by the bytes it has, and nothing can be checked
//! against a checksum ([`Reader::has_checksum`] says so, for the run log). A reader that names no
//! such identity (the converged-state file, which never existed in the first format) refuses it.
use crate::sha256::Hasher;
use crate::storage::{Precision, Sample};
use crate::{files::atomic_write, Context, Error, Reservation, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    ops::Deref,
    path::{Path, PathBuf},
};

/// The first bytes of every container file.
const MAGIC: &[u8; 8] = b"MNDSCF02";
/// The magic of the first format, which had no manifest and no trailer.
const MAGIC_V1: &[u8; 8] = b"MNDSCF01";
/// The format version after the magic.
pub const VERSION: u64 = 2;
/// The longest name or identity text a file may declare.
const LONGEST_TEXT: u64 = 1 << 16;
/// The most identity pairs a file may declare.
const MOST_PAIRS: u64 = 64;
/// Numbers read from the file at a time.
const CHUNK: usize = 1024;
/// The bytes of the trailer: a SHA-256 in lowercase hex.
const TRAILER: u64 = 64;
/// The bytes streamed through the checksum at a time.
const STREAM: usize = 1 << 16;
/// The section types.
const REAL: u64 = 1;
const INDEX: u64 = 2;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

fn io(error: std::io::Error) -> Error {
    invalid(format!("checkpoint file: {error}"))
}

/// What a run was asked to write and to resume from: the path and the interval of the
/// checkpoint it writes (every `every` completed steps), and the file it continues.
#[derive(Clone, Debug)]
pub struct Schedule {
    write: Option<(PathBuf, usize)>,
    resume: Option<PathBuf>,
}

const INCOMPLETE: &str = "an SCF checkpoint needs checkpoint= (a path) together with \
                           checkpoint_every= (a positive integer: the steps between two writes)";

impl Schedule {
    /// The schedule of a request; `None` when nothing is asked. A path without an interval, or
    /// an interval without a path, or an interval of zero, is refused.
    pub fn new(
        checkpoint: Option<&str>,
        every: Option<usize>,
        resume: Option<&str>,
    ) -> Result<Option<Self>> {
        let write = match (checkpoint, every) {
            (None, None) => None,
            (Some(path), Some(every)) if every >= 1 => Some((PathBuf::from(path), every)),
            _ => return Err(invalid(INCOMPLETE)),
        };
        let resume = resume.map(PathBuf::from);
        if write.is_none() && resume.is_none() {
            return Ok(None);
        }
        Ok(Some(Self { write, resume }))
    }

    /// The file to write after the completed step `step` (steps count from 1), if one is due.
    pub fn due(&self, step: usize) -> Option<&Path> {
        self.write
            .as_ref()
            .filter(|(_, every)| step % every == 0)
            .map(|(path, _)| path.as_path())
    }

    /// The file this run continues, if it continues one.
    pub fn resume(&self) -> Option<&Path> {
        self.resume.as_deref()
    }
}

fn put_number(out: &mut dyn Write, value: u64) -> Result<()> {
    out.write_all(&value.to_le_bytes()).map_err(io)
}

fn put_text(out: &mut dyn Write, text: &str) -> Result<()> {
    put_number(out, text.len() as u64)?;
    out.write_all(text.as_bytes()).map_err(io)
}

/// A writer that counts and checksums every byte it passes on.
struct Counted<'a> {
    out: &'a mut dyn Write,
    hasher: Hasher,
    written: u64,
}

impl Write for Counted<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.out.write_all(bytes)?;
        self.hasher.update(bytes);
        self.written += bytes.len() as u64;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

/// One section as the manifest records it.
struct Entry {
    name: String,
    kind: u64,
    count: u64,
    offset: u64,
}

/// The sections a file is being written with.
pub struct Sections<'a> {
    out: Counted<'a>,
    remaining: usize,
    entries: Vec<Entry>,
    /// The bytes of a number of the file: 8 for float64, 4 for float32.
    width: usize,
}

impl Sections<'_> {
    /// The next section: `values` under `name` (a name is used once), as float64 numbers.
    pub fn put(&mut self, name: &str, values: &[f64]) -> Result<()> {
        self.put_as(name, values)
    }

    fn begin(&mut self, name: &str, kind: u64, count: usize) -> Result<()> {
        if self.remaining == 0 {
            return Err(invalid(format!(
                "checkpoint section {name} is more than the file announced"
            )));
        }
        if self.entries.iter().any(|written| written.name == name) {
            return Err(invalid(format!(
                "checkpoint section {name} is written twice"
            )));
        }
        self.remaining -= 1;
        put_text(&mut self.out, name)?;
        put_number(&mut self.out, kind)?;
        put_number(&mut self.out, count as u64)?;
        self.entries.push(Entry {
            name: name.to_string(),
            kind,
            count: count as u64,
            offset: self.out.written,
        });
        Ok(())
    }

    /// The next section: `values` under `name` (a name is used once), in the number width of the
    /// file ([`write_as`]): a float32 file holds float32 bits.
    pub fn put_as<T: Sample>(&mut self, name: &str, values: &[T]) -> Result<()> {
        self.begin(name, REAL, values.len())?;
        let mut bytes = Vec::with_capacity(self.width * values.len().min(CHUNK));
        for chunk in values.chunks(CHUNK) {
            bytes.clear();
            for value in chunk {
                if self.width == 4 {
                    bytes.extend_from_slice(&(value.widen() as f32).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&value.widen().to_le_bytes());
                }
            }
            self.out.write_all(&bytes).map_err(io)?;
        }
        Ok(())
    }

    /// The next section: the integers `values` under `name`, eight bytes each in a file of
    /// either precision.
    pub fn put_indices(&mut self, name: &str, values: &[u64]) -> Result<()> {
        self.begin(name, INDEX, values.len())?;
        let mut bytes = Vec::with_capacity(8 * values.len().min(CHUNK));
        for chunk in values.chunks(CHUNK) {
            bytes.clear();
            for value in chunk {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.out.write_all(&bytes).map_err(io)?;
        }
        Ok(())
    }
}

/// The identity entry that marks a file of float32 numbers; a file without it is float64.
const PRECISION_KEY: &str = "precision";
const FLOAT32: &str = "float32";

/// Writes the file `path` atomically: `kind` of calculation, its `identity` (named digests), and
/// the `sections` sections `body` puts, in any order. A `body` that fails, or puts another
/// number of sections than announced, leaves the previous file of `path` untouched.
pub fn write(
    path: &Path,
    kind: &str,
    identity: &[(&str, &str)],
    sections: usize,
    body: impl FnOnce(&mut Sections<'_>) -> Result<()>,
) -> Result<()> {
    write_as(path, kind, identity, Precision::Float64, sections, body)
}

/// [`write`] with the numbers of the file in `precision`: float32 writes four-byte numbers and
/// records the precision in the identity.
pub fn write_as(
    path: &Path,
    kind: &str,
    identity: &[(&str, &str)],
    precision: Precision,
    sections: usize,
    body: impl FnOnce(&mut Sections<'_>) -> Result<()>,
) -> Result<()> {
    let tag = [(PRECISION_KEY, FLOAT32)];
    let tagged = precision == Precision::Float32;
    atomic_write(path, |raw| {
        let mut out = Counted {
            out: raw,
            hasher: Hasher::new(),
            written: 0,
        };
        out.write_all(MAGIC).map_err(io)?;
        put_number(&mut out, VERSION)?;
        put_text(&mut out, kind)?;
        put_number(&mut out, (identity.len() + usize::from(tagged)) as u64)?;
        for (key, value) in identity.iter().chain(tag.iter().take(usize::from(tagged))) {
            put_text(&mut out, key)?;
            put_text(&mut out, value)?;
        }
        put_number(&mut out, sections as u64)?;
        let mut list = Sections {
            out,
            remaining: sections,
            entries: Vec::new(),
            width: if tagged { 4 } else { 8 },
        };
        body(&mut list)?;
        if list.remaining != 0 {
            return Err(invalid(format!(
                "the checkpoint announced {sections} sections and {} were written",
                sections - list.remaining
            )));
        }
        let Sections {
            mut out, entries, ..
        } = list;
        let manifest = out.written;
        put_number(&mut out, entries.len() as u64)?;
        for entry in &entries {
            put_text(&mut out, &entry.name)?;
            put_number(&mut out, entry.kind)?;
            put_number(&mut out, entry.count)?;
            put_number(&mut out, entry.offset)?;
        }
        put_number(&mut out, manifest)?;
        let Counted { out, hasher, .. } = out;
        out.write_all(hasher.finish().as_bytes()).map_err(io)
    })
}

/// A position in a file of known length: nothing is read past the end, and no size is trusted
/// before it is compared with what is left.
struct Cursor<'f> {
    file: &'f mut File,
    at: u64,
    /// The end of what a cursor may read: the byte before the manifest offset and the trailer.
    length: u64,
    /// Every text is reserved before it is allocated, and the reservation is kept with the cursor
    /// until the text it covers is dropped (a [`Header`] or the [`Reader`]'s names take it over).
    context: &'f Context,
    held: Vec<Reservation>,
}

impl Cursor<'_> {
    fn left(&self) -> u64 {
        self.length - self.at
    }

    fn cut(&self) -> Error {
        invalid("the checkpoint file ends before the content it declares")
    }

    fn take(&mut self, count: u64) -> Result<Vec<u8>> {
        if count > self.left() {
            return Err(self.cut());
        }
        let count = usize::try_from(count).map_err(|_| Error::Overflow)?;
        self.held.push(self.context.reserve(count)?);
        let mut bytes = vec![0u8; count];
        self.file.read_exact(&mut bytes).map_err(io)?;
        self.at += count as u64;
        Ok(bytes)
    }

    fn number(&mut self) -> Result<u64> {
        if self.left() < 8 {
            return Err(self.cut());
        }
        let mut word = [0u8; 8];
        self.file.read_exact(&mut word).map_err(io)?;
        self.at += 8;
        Ok(u64::from_le_bytes(word))
    }

    fn text(&mut self) -> Result<String> {
        let count = self.number()?;
        if count > LONGEST_TEXT {
            return Err(invalid(format!(
                "the checkpoint file declares a text of {count} bytes"
            )));
        }
        String::from_utf8(self.take(count)?)
            .map_err(|_| invalid("the checkpoint file holds a text that is not UTF-8"))
    }

    fn seek(&mut self, to: u64) -> Result<()> {
        if to > self.length {
            return Err(self.cut());
        }
        self.file.seek(SeekFrom::Start(to)).map_err(io)?;
        self.at = to;
        Ok(())
    }
}

/// A section read from a file and the reservation that holds it from the context.
pub struct Section<T = f64> {
    values: Vec<T>,
    _held: Reservation,
}

impl<T> std::fmt::Debug for Section<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Section({} numbers)", self.values.len())
    }
}

impl<T> Deref for Section<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.values
    }
}

/// One section of an open file: its name, its type, the byte offset of its words and their count.
struct Located {
    name: String,
    kind: u64,
    offset: u64,
    count: usize,
}

/// An open container file whose trailer, version and identity were checked.
pub struct Reader<'a> {
    context: &'a Context,
    file: File,
    shown: String,
    index: Vec<Located>,
    /// The bytes of a real number of the file: 8 for float64, 4 for float32.
    width: usize,
    /// The manifest the reader keeps: its entries and their names, reserved before they are read.
    _manifest: Vec<Reservation>,
    /// Whether the file carried a SHA-256 trailer that was checked: the first format has none.
    checksummed: bool,
}

/// What the header of a file holds, read after its trailer was verified.
struct Header {
    kind: String,
    identity: Vec<(String, String)>,
    width: usize,
    /// The byte after the section count: where the first section starts.
    body: u64,
    manifest: u64,
    /// The reservations of the texts above, held as long as they are.
    _held: Vec<Reservation>,
}

/// Opens `path`, streams all of it through the checksum and reads its header; the file's length is
/// returned with the open handle positioned after the header.
fn open_verified(path: &Path, context: &Context) -> Result<(File, String, u64, Header)> {
    let shown = path.display().to_string();
    let mut file = File::open(path)
        .map_err(|e| invalid(format!("cannot open the SCF checkpoint {shown}: {e}")))?;
    let length = file.metadata().map_err(io)?.len();
    let not_ours = || {
        invalid(format!(
            "{shown} is not a Mandacaru SCF checkpoint (a wavefunction checkpoint and any \
             other file are refused): resume from a file an SCF run wrote"
        ))
    };
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).map_err(|_| not_ours())?;
    if &magic == MAGIC_V1 {
        return Err(invalid(format!(
            "{shown} was written in the first checkpoint format (MNDSCF01), which has no checksum \
             and is no longer read: run the calculation again to write a new file"
        )));
    }
    if &magic != MAGIC {
        return Err(not_ours());
    }
    // The shortest file: magic, version, two texts of length zero, the counts, the manifest
    // offset and the trailer.
    if length < 8 * 8 + TRAILER {
        return Err(invalid(format!(
            "{shown} is cut short: it ends before its trailer"
        )));
    }
    // The trailer first: every byte before it, streamed in a fixed buffer.
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    let mut hasher = Hasher::new();
    // The fixed buffer of the stream is part of the reader's memory.
    let stream = STREAM.min(usize::try_from(length).unwrap_or(STREAM));
    let _stream = context.reserve(stream)?;
    let mut buffer = vec![0u8; stream];
    let mut left = length - TRAILER;
    while left > 0 {
        let take = left.min(STREAM as u64) as usize;
        file.read_exact(&mut buffer[..take]).map_err(io)?;
        hasher.update(&buffer[..take]);
        left -= take as u64;
    }
    let mut stored = [0u8; TRAILER as usize];
    file.read_exact(&mut stored).map_err(io)?;
    if hasher.finish().as_bytes() != stored {
        return Err(invalid(format!(
            "{shown} fails its SHA-256 check: the file is damaged, cut short or was edited"
        )));
    }
    let mut cursor = Cursor {
        file: &mut file,
        at: 0,
        length: length - TRAILER,
        context,
        held: Vec::new(),
    };
    cursor.held.push(context.reserve(shown.len())?);
    cursor.seek(8)?;
    let version = cursor.number()?;
    if version != VERSION {
        return Err(invalid(format!(
            "{shown} is of format version {version}; this build reads version {VERSION}"
        )));
    }
    let kind = cursor.text()?;
    let pairs = cursor.number()?;
    if pairs > MOST_PAIRS {
        return Err(invalid(format!(
            "the checkpoint file declares {pairs} identity entries"
        )));
    }
    // The pairs are reserved before the list that holds them is allocated.
    cursor.held.push(context.reserve(crate::product(&[
        pairs as usize,
        std::mem::size_of::<(String, String)>(),
    ])?)?);
    let mut identity = Vec::with_capacity(pairs as usize);
    for _ in 0..pairs {
        let key = cursor.text()?;
        let value = cursor.text()?;
        identity.push((key, value));
    }
    let width = if identity
        .iter()
        .any(|(key, value)| key == PRECISION_KEY && value == FLOAT32)
    {
        4
    } else {
        8
    };
    let _announced = cursor.number()?;
    let body = cursor.at;
    // The offset of the manifest sits just before the trailer.
    cursor.seek(length - TRAILER - 8)?;
    let manifest = cursor.number()?;
    if manifest < body || manifest > length - TRAILER - 8 {
        return Err(invalid(format!(
            "{shown} declares a manifest outside the file"
        )));
    }
    let held = std::mem::take(&mut cursor.held);
    Ok((
        file,
        shown,
        length,
        Header {
            kind,
            identity,
            width,
            body,
            manifest,
            _held: held,
        },
    ))
}

/// The precision of the numbers of the container file `path`: float32 when its identity records
/// it, float64 otherwise. The file is checked (magic, trailer, version) first.
pub fn file_precision(context: &Context, path: &Path) -> Result<Precision> {
    if is_first_format(path) {
        let first = first_format_header(context, path)?;
        return Ok(if first.width == 4 {
            Precision::Float32
        } else {
            Precision::Float64
        });
    }
    let (_, _, _, header) = open_verified(path, context)?;
    Ok(if header.width == 4 {
        Precision::Float32
    } else {
        Precision::Float64
    })
}

/// Whether `path` starts with the magic of the first format.
fn is_first_format(path: &Path) -> bool {
    let mut magic = [0u8; 8];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut magic))
        .is_ok()
        && &magic == MAGIC_V1
}

/// What the header of a file of the first format holds: its kind, identity and the count of its
/// sections, with the byte where the first one starts. The whole file is the body: no manifest,
/// no trailer.
struct FirstFormat {
    file: File,
    shown: String,
    length: u64,
    kind: String,
    identity: Vec<(String, String)>,
    width: usize,
    body: u64,
    sections: u64,
    held: Vec<Reservation>,
}

fn first_format_header(context: &Context, path: &Path) -> Result<FirstFormat> {
    let shown = path.display().to_string();
    let mut file = File::open(path)
        .map_err(|e| invalid(format!("cannot open the SCF checkpoint {shown}: {e}")))?;
    let length = file.metadata().map_err(io)?.len();
    let mut cursor = Cursor {
        file: &mut file,
        at: 0,
        length,
        context,
        held: vec![context.reserve(shown.len())?],
    };
    cursor.seek(8)?;
    let kind = cursor.text()?;
    let pairs = cursor.number()?;
    if pairs > MOST_PAIRS {
        return Err(invalid(format!(
            "the checkpoint file declares {pairs} identity entries"
        )));
    }
    cursor.held.push(context.reserve(crate::product(&[
        pairs as usize,
        std::mem::size_of::<(String, String)>(),
    ])?)?);
    let mut identity = Vec::with_capacity(pairs as usize);
    for _ in 0..pairs {
        let key = cursor.text()?;
        let value = cursor.text()?;
        identity.push((key, value));
    }
    let width = if identity
        .iter()
        .any(|(key, value)| key == PRECISION_KEY && value == FLOAT32)
    {
        4
    } else {
        8
    };
    let sections = cursor.number()?;
    let (body, held) = (cursor.at, std::mem::take(&mut cursor.held));
    Ok(FirstFormat {
        file,
        shown,
        length,
        kind,
        identity,
        width,
        body,
        sections,
        held,
    })
}

impl<'a> Reader<'a> {
    /// Opens `path`, which must be a container file of `kind` written for this `identity`
    /// (named digests); a file of another kind, format version or calculation, with a wrong
    /// checksum, truncated, or declaring more than it holds is refused by name.
    pub fn open(
        context: &'a Context,
        path: &Path,
        kind: &str,
        identity: &[(&str, &str)],
    ) -> Result<Self> {
        Self::open_either(context, path, kind, identity, None)
    }

    /// [`Reader::open`] for a file that may be of the first format: such a file (`MNDSCF01`) is
    /// checked against `first_format`, the identity the first format's writer computed, and read
    /// without a checksum; a file of the current format is checked against `identity`. With
    /// `None` a file of the first format is refused by name.
    pub fn open_either(
        context: &'a Context,
        path: &Path,
        kind: &str,
        identity: &[(&str, &str)],
        first_format: Option<&[(&str, &str)]>,
    ) -> Result<Self> {
        if is_first_format(path) {
            return match first_format {
                Some(written_as) => Self::open_first_format(context, path, kind, written_as),
                None => Err(invalid(format!(
                    "{} was written in the first checkpoint format (MNDSCF01), which this file \
                     kind never had",
                    path.display()
                ))),
            };
        }
        let (mut file, shown, length, header) = open_verified(path, context)?;
        if header.kind != kind {
            return Err(invalid(format!(
                "{shown} is the checkpoint of a {} run; this run is a {kind} run",
                header.kind
            )));
        }
        let differing: Vec<&str> = identity
            .iter()
            .filter(|(key, value)| {
                header
                    .identity
                    .iter()
                    .find(|(name, _)| name == key)
                    .is_none_or(|(_, stored)| stored != value)
            })
            .map(|(key, _)| *key)
            .collect();
        if !differing.is_empty() {
            return Err(invalid(format!(
                "{shown} was written by another calculation: its {} differ from this run's \
                 (a checkpoint resumes the same system, method and option set only)",
                differing.join(", ")
            )));
        }
        let width = header.width;
        let mut cursor = Cursor {
            file: &mut file,
            at: 0,
            length: length - TRAILER - 8,
            context,
            held: Vec::new(),
        };
        cursor.seek(header.manifest)?;
        let count = cursor.number()?;
        // An entry holds at least its name length, type, count and offset: thirty-two bytes.
        if count > cursor.left() / 32 {
            return Err(cursor.cut());
        }
        // The entries are bounded by what the manifest holds of the file; each name is reserved as
        // the cursor reads it.
        let entries = context.reserve(crate::product(&[
            count as usize,
            std::mem::size_of::<Located>(),
        ])?)?;
        let mut index: Vec<Located> = Vec::with_capacity(count as usize);
        let mut floor = header.body;
        for _ in 0..count {
            let name = cursor.text()?;
            let kind = cursor.number()?;
            let numbers = cursor.number()?;
            let offset = cursor.number()?;
            let bytes = numbers
                .checked_mul(if kind == INDEX { 8 } else { width as u64 })
                .ok_or_else(|| invalid(format!("{shown} declares a section too large")))?;
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| invalid(format!("{shown} declares a section too large")))?;
            if kind != REAL && kind != INDEX {
                return Err(invalid(format!(
                    "{shown} declares the section {name} of an unknown type"
                )));
            }
            // A section sits after the header and the sections before it, and ends before the
            // manifest: what a section declares is what the file has.
            if offset < floor || end > header.manifest {
                return Err(invalid(format!(
                    "{shown} declares the section {name} outside the file or over another section"
                )));
            }
            if index.iter().any(|known| known.name == name) {
                return Err(invalid(format!(
                    "{shown} declares the section {name} twice"
                )));
            }
            floor = end;
            index.push(Located {
                name,
                kind,
                offset,
                count: numbers as usize,
            });
        }
        if cursor.left() != 0 {
            return Err(invalid(format!(
                "{shown} has {} bytes after its manifest",
                cursor.left()
            )));
        }
        let mut held = std::mem::take(&mut cursor.held);
        held.push(entries);
        held.push(context.reserve(shown.len())?);
        Ok(Self {
            context,
            file,
            shown,
            index,
            width,
            _manifest: held,
            checksummed: true,
        })
    }

    /// Whether the file carried a trailer that was checked: `false` for a file of the first
    /// format, whose contents nothing but its sizes vouches for.
    pub fn has_checksum(&self) -> bool {
        self.checksummed
    }

    fn open_first_format(
        context: &'a Context,
        path: &Path,
        kind: &str,
        identity: &[(&str, &str)],
    ) -> Result<Self> {
        let first = first_format_header(context, path)?;
        let FirstFormat {
            mut file,
            shown,
            length,
            kind: found,
            identity: written,
            width,
            body,
            sections,
            held,
        } = first;
        if found != kind {
            return Err(invalid(format!(
                "{shown} is the checkpoint of a {found} run; this run is a {kind} run"
            )));
        }
        let differing: Vec<&str> = identity
            .iter()
            .filter(|(key, value)| {
                written
                    .iter()
                    .find(|(name, _)| name == key)
                    .is_none_or(|(_, stored)| stored != value)
            })
            .map(|(key, _)| *key)
            .collect();
        if !differing.is_empty() {
            return Err(invalid(format!(
                "{shown} was written by another calculation: its {} differ from this run's \
                 (a checkpoint resumes the same system, method and option set only)",
                differing.join(", ")
            )));
        }
        let mut cursor = Cursor {
            file: &mut file,
            at: 0,
            length,
            context,
            held: Vec::new(),
        };
        cursor.seek(body)?;
        // A section holds at least its name length and its count: sixteen bytes.
        if sections > cursor.left() / 16 {
            return Err(cursor.cut());
        }
        let entries = context.reserve(crate::product(&[
            sections as usize,
            std::mem::size_of::<Located>(),
        ])?)?;
        let mut index: Vec<Located> = Vec::with_capacity(sections as usize);
        for _ in 0..sections {
            let name = cursor.text()?;
            let numbers = cursor.number()?;
            if numbers > cursor.left() / width as u64 {
                return Err(cursor.cut());
            }
            if index.iter().any(|known| known.name == name) {
                return Err(invalid(format!(
                    "{shown} declares the section {name} twice"
                )));
            }
            index.push(Located {
                name,
                kind: REAL,
                offset: cursor.at,
                count: numbers as usize,
            });
            cursor.seek(cursor.at + numbers * width as u64)?;
        }
        if cursor.left() != 0 {
            return Err(invalid(format!(
                "{shown} has {} bytes after its last section",
                cursor.left()
            )));
        }
        let mut held = held;
        held.append(&mut cursor.held);
        held.push(entries);
        Ok(Self {
            context,
            file,
            shown,
            index,
            width,
            _manifest: held,
            checksummed: false,
        })
    }

    /// Whether the file has a section `name`.
    pub fn has(&self, name: &str) -> bool {
        self.index.iter().any(|known| known.name == name)
    }

    /// The count of numbers the manifest gives the section `name`, before anything is read or
    /// reserved: a reader compares it with the size the calculation needs.
    pub fn len(&self, name: &str) -> Option<usize> {
        self.index
            .iter()
            .find(|known| known.name == name)
            .map(|known| known.count)
    }

    fn locate(&self, name: &str, kind: u64) -> Result<(u64, usize)> {
        let found = self
            .index
            .iter()
            .find(|known| known.name == name)
            .ok_or_else(|| {
                invalid(format!(
                    "the SCF checkpoint {} has no section {name}",
                    self.shown
                ))
            })?;
        if found.kind != kind {
            return Err(invalid(format!(
                "the section {name} of {} holds {}, not {}",
                self.shown,
                if found.kind == INDEX {
                    "integers"
                } else {
                    "real numbers"
                },
                if kind == INDEX {
                    "integers"
                } else {
                    "real numbers"
                },
            )));
        }
        Ok((found.offset, found.count))
    }

    /// The numbers of the section `name` as float64, reserved from the context before they are
    /// read.
    pub fn get(&mut self, name: &str) -> Result<Section> {
        self.get_as(name)
    }

    /// The numbers of the section `name` in the scalar `T`, reserved from the context before
    /// they are read: a number of a file of the other precision is converted once, as it is read.
    pub fn get_as<T: Sample>(&mut self, name: &str) -> Result<Section<T>> {
        let width = self.width;
        let (offset, count) = self.locate(name, REAL)?;
        let held = self.context.reserve(
            count
                .checked_mul(std::mem::size_of::<T>().max(width))
                .ok_or(Error::Overflow)?,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::Allocation)?;
        self.file.seek(SeekFrom::Start(offset)).map_err(io)?;
        let mut buffer = [0u8; 8 * CHUNK];
        let mut left = count;
        while left > 0 {
            let take = left.min(CHUNK);
            self.file
                .read_exact(&mut buffer[..width * take])
                .map_err(io)?;
            for word in buffer[..width * take].chunks_exact(width) {
                values.push(if width == 4 {
                    let mut bytes = [0u8; 4];
                    bytes.copy_from_slice(word);
                    T::narrow(f64::from(f32::from_le_bytes(bytes)))
                } else {
                    let mut bytes = [0u8; 8];
                    bytes.copy_from_slice(word);
                    T::narrow(f64::from_le_bytes(bytes))
                });
            }
            left -= take;
        }
        Ok(Section {
            values,
            _held: held,
        })
    }

    /// The integers of the section `name`, reserved from the context before they are read.
    pub fn get_indices(&mut self, name: &str) -> Result<Section<u64>> {
        let (offset, count) = self.locate(name, INDEX)?;
        let held = self
            .context
            .reserve(count.checked_mul(8).ok_or(Error::Overflow)?)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::Allocation)?;
        self.file.seek(SeekFrom::Start(offset)).map_err(io)?;
        let mut buffer = [0u8; 8 * CHUNK];
        let mut left = count;
        while left > 0 {
            let take = left.min(CHUNK);
            self.file.read_exact(&mut buffer[..8 * take]).map_err(io)?;
            for word in buffer[..8 * take].chunks_exact(8) {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(word);
                values.push(u64::from_le_bytes(bytes));
            }
            left -= take;
        }
        Ok(Section {
            values,
            _held: held,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256;

    fn scratch(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "mandacaru-checkpoint-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&folder).unwrap();
        folder.join("scf.checkpoint")
    }

    const IDENTITY: [(&str, &str); 3] = [("system", "a1"), ("method", "rhf"), ("options", "o1")];

    fn written(path: &Path) {
        write(path, "toy", &IDENTITY, 3, |sections| {
            sections.put("a", &[1.0, -0.0, f64::INFINITY, 1e-310])?;
            sections.put_indices("n", &[3, 0, u64::MAX])?;
            sections.put("b", &[])
        })
        .unwrap();
    }

    /// The file with its trailer recomputed over the bytes as they now are: the damage of a
    /// writer that is not honest about its sizes.
    fn resealed(bytes: &[u8]) -> Vec<u8> {
        let body = &bytes[..bytes.len() - TRAILER as usize];
        let mut sealed = body.to_vec();
        sealed.extend_from_slice(sha256(body).as_bytes());
        sealed
    }

    #[test]
    fn the_numbers_come_back_with_their_bits_and_a_schedule_says_when_to_write() {
        let path = scratch("bits");
        written(&path);
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let mut reader = Reader::open(&ctx, &path, "toy", &IDENTITY).unwrap();
        let a = reader.get("a").unwrap();
        let bits: Vec<u64> = a.iter().map(|v| v.to_bits()).collect();
        let want: Vec<u64> = [1.0f64, -0.0, f64::INFINITY, 1e-310]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, want);
        assert_eq!(&*reader.get_indices("n").unwrap(), &[3, 0, u64::MAX]);
        assert!(reader.get("b").unwrap().is_empty());
        assert!(reader.has("a") && !reader.has("c"));
        assert!(reader
            .get("c")
            .unwrap_err()
            .to_string()
            .contains("no section c"));
        let message = reader.get("n").unwrap_err().to_string();
        assert!(message.contains("integers, not real"), "{message}");
        let message = reader.get_indices("a").unwrap_err().to_string();
        assert!(message.contains("real numbers, not integers"), "{message}");
        let schedule = Schedule::new(Some("x"), Some(3), None).unwrap().unwrap();
        assert!(
            schedule.due(2).is_none() && schedule.due(3).is_some() && schedule.due(6).is_some()
        );
        assert!(Schedule::new(None, None, None).unwrap().is_none());
        assert!(Schedule::new(Some("x"), None, None).is_err());
        assert!(Schedule::new(None, Some(2), None).is_err());
        assert!(Schedule::new(Some("x"), Some(0), None).is_err());
    }

    #[test]
    fn a_float32_file_holds_four_bytes_a_number_and_reads_back_exactly() {
        let path = scratch("single");
        let values = [1.5f32, -0.25, f32::MIN_POSITIVE, 3.0e38];
        write_as(&path, "toy", &IDENTITY, Precision::Float32, 2, |sections| {
            sections.put_as("v", &values)?;
            sections.put_indices("n", &[7])
        })
        .unwrap();
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        assert_eq!(file_precision(&ctx, &path).unwrap(), Precision::Float32);
        let mut reader = Reader::open(&ctx, &path, "toy", &IDENTITY).unwrap();
        let back = reader.get_as::<f32>("v").unwrap();
        assert!(back
            .iter()
            .zip(values)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(&*reader.get_indices("n").unwrap(), &[7]);
        let wide = std::fs::metadata(&path).unwrap().len();
        written(&scratch("single-wide"));
        assert!(wide < std::fs::metadata(scratch("single-wide")).unwrap().len());
    }

    #[test]
    fn another_calculation_or_another_kind_of_file_is_refused_by_name() {
        let path = scratch("identity");
        written(&path);
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let other = [("system", "a1"), ("method", "uhf"), ("options", "o2")];
        let message = Reader::open(&ctx, &path, "toy", &other)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("method, options"), "{message}");
        let message = Reader::open(&ctx, &path, "crystal", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(
            message.contains("toy") && message.contains("crystal"),
            "{message}"
        );
        std::fs::write(&path, b"{\"not\": \"ours\"}").unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(
            message.contains("not a Mandacaru SCF checkpoint"),
            "{message}"
        );
    }

    #[test]
    fn a_damaged_edited_or_truncated_file_fails_its_checksum_before_any_section_is_reserved() {
        let path = scratch("tampered");
        written(&path);
        let bytes = std::fs::read(&path).unwrap();
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let refused = |damaged: &[u8]| {
            std::fs::write(&path, damaged).unwrap();
            Reader::open(&ctx, &path, "toy", &IDENTITY)
                .err()
                .unwrap()
                .to_string()
        };
        // A number of section "a" changed: nothing else in the file notices.
        let at = bytes
            .windows(8)
            .position(|w| w == 1.0f64.to_le_bytes())
            .unwrap();
        let mut edited = bytes.clone();
        edited[at] ^= 1;
        assert!(refused(&edited).contains("SHA-256"));
        // The file cut anywhere, with or without the trailer.
        for cut in [5, 40, 200, bytes.len() / 2, bytes.len() - 1] {
            let message = refused(&bytes[..cut.min(bytes.len() - 1)]);
            assert!(
                message.contains("SHA-256")
                    || message.contains("cut short")
                    || message.contains("not a Mandacaru"),
                "{cut}: {message}"
            );
        }
        // At most the stream's buffer and the manifest's bookkeeping were reserved: no section.
        assert!(
            ctx.memory_peak() <= 2 * bytes.len(),
            "{}",
            ctx.memory_peak()
        );
    }

    #[test]
    fn a_file_that_declares_more_than_it_holds_is_refused_by_the_reader_even_with_a_good_checksum()
    {
        let path = scratch("dishonest");
        written(&path);
        let bytes = std::fs::read(&path).unwrap();
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        // The count of section "a" (4 numbers), in the manifest, rewritten as 2^40 numbers.
        let manifest = u64::from_le_bytes(
            bytes[bytes.len() - TRAILER as usize - 8..bytes.len() - TRAILER as usize]
                .try_into()
                .unwrap(),
        ) as usize;
        let entry = manifest + 8 + 8 + 1;
        // name length, "a", type, then the count.
        let at = entry + 8;
        assert_eq!(&bytes[at..at + 8], 4u64.to_le_bytes());
        let mut huge = bytes.clone();
        huge[at..at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        std::fs::write(&path, resealed(&huge)).unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("outside the file"), "{message}");
        // The manifest offset moved into the header.
        let mut early = bytes.clone();
        let at = bytes.len() - TRAILER as usize - 8;
        early[at..at + 8].copy_from_slice(&4u64.to_le_bytes());
        std::fs::write(&path, resealed(&early)).unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("manifest"), "{message}");
        // At most the stream's buffer and the manifest's bookkeeping were reserved: no section.
        assert!(
            ctx.memory_peak() <= 2 * bytes.len(),
            "{}",
            ctx.memory_peak()
        );
    }

    #[test]
    fn another_format_version_and_a_file_of_the_first_format_are_refused_by_name() {
        let path = scratch("version");
        written(&path);
        let bytes = std::fs::read(&path).unwrap();
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let mut future = bytes.clone();
        future[8..16].copy_from_slice(&3u64.to_le_bytes());
        std::fs::write(&path, resealed(&future)).unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("version 3"), "{message}");
        let mut old = bytes.clone();
        old[..8].copy_from_slice(MAGIC_V1);
        std::fs::write(&path, &old).unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("first checkpoint format"), "{message}");
    }

    /// A file of the first format, byte for byte as its writer made it: the magic, the kind, the
    /// identity, the count of sections and each section's name, count and words; no manifest and
    /// no trailer.
    fn first_format(
        path: &Path,
        kind: &str,
        identity: &[(&str, &str)],
        sections: &[(&str, &[f64])],
        float32: bool,
    ) {
        let mut bytes = MAGIC_V1.to_vec();
        let text = |bytes: &mut Vec<u8>, text: &str| {
            bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
            bytes.extend_from_slice(text.as_bytes());
        };
        text(&mut bytes, kind);
        bytes.extend_from_slice(&((identity.len() + usize::from(float32)) as u64).to_le_bytes());
        for (key, value) in identity {
            text(&mut bytes, key);
            text(&mut bytes, value);
        }
        if float32 {
            text(&mut bytes, PRECISION_KEY);
            text(&mut bytes, FLOAT32);
        }
        bytes.extend_from_slice(&(sections.len() as u64).to_le_bytes());
        for (name, values) in sections {
            text(&mut bytes, name);
            bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in *values {
                if float32 {
                    bytes.extend_from_slice(&(*value as f32).to_le_bytes());
                } else {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn a_file_of_the_first_format_is_read_as_it_always_was_when_its_identity_is_named() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let path = scratch("first");
        let sections: [(&str, &[f64]); 2] = [("a", &[1.0, -0.0, 1e-310]), ("b", &[])];
        first_format(&path, "toy", &IDENTITY, &sections, false);
        // The container's own identity (what a new file carries) is not what the old file has.
        let current = [
            ("system", "a1"),
            ("method", "rhf"),
            ("options", "o1"),
            ("datasets", "d"),
        ];
        let mut reader =
            Reader::open_either(&ctx, &path, "toy", &current, Some(&IDENTITY)).unwrap();
        assert!(!reader.has_checksum());
        let bits: Vec<u64> = reader
            .get("a")
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(bits, [1.0f64, -0.0, 1e-310].map(f64::to_bits));
        assert!(reader.get("b").unwrap().is_empty());
        assert_eq!(file_precision(&ctx, &path).unwrap(), Precision::Float64);
        // A file of another calculation or kind is refused by name, as before.
        let other = [("system", "a1"), ("method", "uhf"), ("options", "o1")];
        let message = Reader::open_either(&ctx, &path, "toy", &current, Some(&other))
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("method"), "{message}");
        let message = Reader::open_either(&ctx, &path, "crystal", &current, Some(&IDENTITY))
            .err()
            .unwrap()
            .to_string();
        assert!(
            message.contains("toy") && message.contains("crystal"),
            "{message}"
        );
        // A reader that names no first-format identity refuses it by name.
        let message = Reader::open(&ctx, &path, "toy", &current)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("first checkpoint format"), "{message}");
        // A file that declares more than it has is bounded by its bytes.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        let message = Reader::open_either(&ctx, &path, "toy", &current, Some(&IDENTITY))
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("ends before"), "{message}");
        // The float32 file carries four-byte numbers and its precision.
        first_format(&path, "toy", &IDENTITY, &sections[..1], true);
        assert_eq!(file_precision(&ctx, &path).unwrap(), Precision::Float32);
        let mut reader =
            Reader::open_either(&ctx, &path, "toy", &current, Some(&IDENTITY)).unwrap();
        let values = reader.get_as::<f32>("a").unwrap();
        assert_eq!(values.len(), 3);
        assert_eq!(values[0], 1.0);
    }

    #[test]
    fn a_write_that_fails_leaves_the_previous_complete_file_and_no_staging_file() {
        let path = scratch("atomic");
        written(&path);
        let before = std::fs::read(&path).unwrap();
        let failed = write(&path, "toy", &IDENTITY, 2, |sections| {
            sections.put("a", &[9.0; 5000])?;
            Err(invalid("killed in the middle"))
        });
        assert!(failed.is_err());
        let short = write(&path, "toy", &IDENTITY, 2, |sections| {
            sections.put("a", &[1.0])
        });
        assert!(short.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let folder = path.parent().unwrap();
        let stray = std::fs::read_dir(folder).unwrap().count();
        assert_eq!(stray, 1, "a staging file was left behind");
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        assert!(Reader::open(&ctx, &path, "toy", &IDENTITY).is_ok());
    }
}
