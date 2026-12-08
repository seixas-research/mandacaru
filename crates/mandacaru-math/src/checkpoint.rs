//! The checkpoint file of an iterative calculation: named lists of numbers written with their
//! exact bits, the identity of what wrote them, and the schedule of writes and resumes.
//!
//! The file is one container read by every self-consistent run that can stop and continue: a
//! magic, the kind of calculation, the identity (named digests: the system, the method, the
//! option set), then the sections, each a name and a list of `f64`. Numbers are stored as their
//! little-endian bits, never as text, so a resumed run reads the very numbers the stopped run
//! held. A file is replaced atomically ([`crate::files::atomic_write`]): a kill during a write
//! leaves the previous complete file.
//!
//! The reader is the reader of an external file: it bounds every size the file declares by the
//! bytes the file has, reserves a section from the [`Context`] before allocating it, and refuses
//! by name a file of another kind or of another calculation.
use crate::storage::{Precision, Sample};
use crate::{files::atomic_write, Context, Error, Reservation, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    ops::Deref,
    path::{Path, PathBuf},
};

/// The first bytes of every checkpoint file.
const MAGIC: &[u8; 8] = b"MNDSCF01";
/// The longest name or identity text a file may declare.
const LONGEST_TEXT: u64 = 1 << 16;
/// The most identity pairs a file may declare.
const MOST_PAIRS: u64 = 64;
/// Numbers read from the file at a time.
const CHUNK: usize = 1024;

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

/// The sections a file is being written with.
pub struct Sections<'a> {
    out: &'a mut dyn Write,
    remaining: usize,
    names: Vec<String>,
    /// The bytes of a number of the file: 8 for float64, 4 for float32.
    width: usize,
}

impl Sections<'_> {
    /// The next section: `values` under `name` (a name is used once), as float64 numbers.
    pub fn put(&mut self, name: &str, values: &[f64]) -> Result<()> {
        self.put_as(name, values)
    }

    /// The next section: `values` under `name` (a name is used once), in the number width of the
    /// file ([`write_as`]): a float32 file holds float32 bits.
    pub fn put_as<T: Sample>(&mut self, name: &str, values: &[T]) -> Result<()> {
        if self.remaining == 0 {
            return Err(invalid(format!(
                "checkpoint section {name} is more than the file announced"
            )));
        }
        if self.names.iter().any(|written| written == name) {
            return Err(invalid(format!(
                "checkpoint section {name} is written twice"
            )));
        }
        self.remaining -= 1;
        self.names.push(name.to_string());
        put_text(self.out, name)?;
        put_number(self.out, values.len() as u64)?;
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
}

/// The identity entry that marks a file of float32 numbers; a file without it is float64, so
/// every file written before the entry existed reads as it always did.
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

/// [`write`] with the numbers of the file in `precision`: float64 is the file [`write`] makes,
/// byte for byte; float32 writes four-byte numbers and records the precision in the identity.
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
    atomic_write(path, |out| {
        out.write_all(MAGIC).map_err(io)?;
        put_text(out, kind)?;
        put_number(out, (identity.len() + usize::from(tagged)) as u64)?;
        for (key, value) in identity.iter().chain(tag.iter().take(usize::from(tagged))) {
            put_text(out, key)?;
            put_text(out, value)?;
        }
        put_number(out, sections as u64)?;
        let mut list = Sections {
            out,
            remaining: sections,
            names: Vec::new(),
            width: if tagged { 4 } else { 8 },
        };
        body(&mut list)?;
        if list.remaining != 0 {
            return Err(invalid(format!(
                "the checkpoint announced {sections} sections and {} were written",
                sections - list.remaining
            )));
        }
        Ok(())
    })
}

/// A position in a file of known length: nothing is read past the end, and no size is trusted
/// before it is compared with what is left.
struct Cursor<'f> {
    file: &'f mut File,
    at: u64,
    length: u64,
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
        let mut bytes = vec![0u8; count as usize];
        self.file.read_exact(&mut bytes).map_err(io)?;
        self.at += count;
        Ok(bytes)
    }

    fn number(&mut self) -> Result<u64> {
        let bytes = self.take(8)?;
        let mut word = [0u8; 8];
        word.copy_from_slice(&bytes);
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

    fn skip(&mut self, count: u64) -> Result<()> {
        if count > self.left() {
            return Err(self.cut());
        }
        self.file
            .seek(SeekFrom::Current(count as i64))
            .map_err(io)?;
        self.at += count;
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

/// An open checkpoint file whose identity was checked against the calculation reading it.
pub struct Reader<'a> {
    context: &'a Context,
    file: File,
    shown: String,
    /// Each section: its name, the byte offset of its numbers and how many there are.
    index: Vec<(String, u64, usize)>,
    /// The bytes of a number of the file: 8 for float64, 4 for float32.
    width: usize,
}

/// The precision of the numbers of the checkpoint file `path`: float32 when its identity records
/// it, float64 otherwise (every file written before the record existed).
pub fn file_precision(path: &Path) -> Result<Precision> {
    let shown = path.display().to_string();
    let mut file = File::open(path)
        .map_err(|e| invalid(format!("cannot open the SCF checkpoint {shown}: {e}")))?;
    let length = file.metadata().map_err(io)?.len();
    let mut cursor = Cursor {
        file: &mut file,
        at: 0,
        length,
    };
    if cursor.take(8)? != MAGIC {
        return Err(invalid(format!(
            "{shown} is not a Mandacaru SCF checkpoint"
        )));
    }
    cursor.text()?;
    let pairs = cursor.number()?;
    if pairs > MOST_PAIRS {
        return Err(invalid(format!(
            "the checkpoint file declares {pairs} identity entries"
        )));
    }
    let mut precision = Precision::Float64;
    for _ in 0..pairs {
        let key = cursor.text()?;
        let value = cursor.text()?;
        if key == PRECISION_KEY && value == FLOAT32 {
            precision = Precision::Float32;
        }
    }
    Ok(precision)
}

impl<'a> Reader<'a> {
    /// Opens `path`, which must be a checkpoint file of `kind` written for this `identity`
    /// (named digests); a file of another kind, of another calculation, truncated, or declaring
    /// more than it holds is refused by name.
    pub fn open(
        context: &'a Context,
        path: &Path,
        kind: &str,
        identity: &[(&str, &str)],
    ) -> Result<Self> {
        let shown = path.display().to_string();
        let mut file = File::open(path)
            .map_err(|e| invalid(format!("cannot open the SCF checkpoint {shown}: {e}")))?;
        let length = file.metadata().map_err(io)?.len();
        let mut cursor = Cursor {
            file: &mut file,
            at: 0,
            length,
        };
        let not_ours = || {
            invalid(format!(
                "{shown} is not a Mandacaru SCF checkpoint (a wavefunction checkpoint and any \
                 other file are refused): resume from a file an SCF run wrote"
            ))
        };
        if cursor.take(8).map_err(|_| not_ours())? != MAGIC {
            return Err(not_ours());
        }
        let found = cursor.text()?;
        if found != kind {
            return Err(invalid(format!(
                "{shown} is the checkpoint of a {found} run; this run is a {kind} run"
            )));
        }
        let pairs = cursor.number()?;
        if pairs > MOST_PAIRS {
            return Err(invalid(format!(
                "the checkpoint file declares {pairs} identity entries"
            )));
        }
        let mut written = Vec::new();
        for _ in 0..pairs {
            let key = cursor.text()?;
            let value = cursor.text()?;
            written.push((key, value));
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
        let width: usize = if written
            .iter()
            .any(|(key, value)| key == PRECISION_KEY && value == FLOAT32)
        {
            4
        } else {
            8
        };
        let count = cursor.number()?;
        // A section holds at least its name length and its count: sixteen bytes.
        if count > cursor.left() / 16 {
            return Err(cursor.cut());
        }
        let mut index: Vec<(String, u64, usize)> = Vec::new();
        for _ in 0..count {
            let name = cursor.text()?;
            let numbers = cursor.number()?;
            if numbers > cursor.left() / width as u64 {
                return Err(cursor.cut());
            }
            if index.iter().any(|(known, _, _)| *known == name) {
                return Err(invalid(format!(
                    "{shown} declares the section {name} twice"
                )));
            }
            index.push((name, cursor.at, numbers as usize));
            cursor.skip(numbers * width as u64)?;
        }
        if cursor.left() != 0 {
            return Err(invalid(format!(
                "{shown} has {} bytes after its last section",
                cursor.left()
            )));
        }
        Ok(Self {
            context,
            file,
            shown,
            index,
            width,
        })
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
        let (offset, count) = self
            .index
            .iter()
            .find(|(known, _, _)| known == name)
            .map(|(_, offset, count)| (*offset, *count))
            .ok_or_else(|| {
                invalid(format!(
                    "the SCF checkpoint {} has no section {name}",
                    self.shown
                ))
            })?;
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
        write(path, "toy", &IDENTITY, 2, |sections| {
            sections.put("a", &[1.0, -0.0, f64::INFINITY, 1e-310])?;
            sections.put("b", &[])
        })
        .unwrap();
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
        assert!(reader.get("b").unwrap().is_empty());
        assert!(reader
            .get("c")
            .unwrap_err()
            .to_string()
            .contains("no section c"));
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
    fn a_truncated_file_and_a_declared_size_beyond_the_file_are_refused_before_any_allocation() {
        let path = scratch("truncated");
        written(&path);
        let bytes = std::fs::read(&path).unwrap();
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 5]).unwrap();
        assert!(Reader::open(&ctx, &path, "toy", &IDENTITY).is_err());
        // The count of section "a" (4 numbers) rewritten as 2^40 numbers.
        let mut huge = bytes.clone();
        let at = bytes
            .windows(8)
            .position(|w| w == 4u64.to_le_bytes())
            .unwrap();
        huge[at..at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        std::fs::write(&path, &huge).unwrap();
        let message = Reader::open(&ctx, &path, "toy", &IDENTITY)
            .err()
            .unwrap()
            .to_string();
        assert!(message.contains("ends before"), "{message}");
        assert_eq!(ctx.memory_peak(), 0);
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
