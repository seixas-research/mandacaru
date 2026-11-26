//! Atomic file replacement: the bytes go to a same-directory stage file, which is flushed and
//! synced, then renamed over the target, so a reader never sees a half-written file.
use crate::{Error, Result};
use std::{
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// Same-directory create-new staging, flush/sync before atomic replacement.
pub fn atomic_write(path: &Path, write: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|e| invalid(format!("cannot create snapshot directory: {e}")))?;
    let name = path
        .file_name()
        .ok_or_else(|| invalid("snapshot path has no filename"))?;
    let mut stage = None;
    for _ in 0..128 {
        let candidate = parent.join(format!(
            ".{}.{}.{}.tmp",
            name.to_string_lossy(),
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                stage = Some((candidate, file));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(invalid(format!("cannot stage snapshot: {e}"))),
        }
    }
    let (staging, file) =
        stage.ok_or_else(|| invalid("cannot allocate unique snapshot staging path"))?;
    let result = (|| {
        let mut out = BufWriter::new(file);
        write(&mut out)?;
        out.flush().map_err(|e| invalid(e.to_string()))?;
        out.get_ref()
            .sync_all()
            .map_err(|e| invalid(e.to_string()))?;
        drop(out);
        fs::rename(&staging, path).map_err(|e| invalid(format!("cannot replace snapshot: {e}")))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&staging);
    }
    result
}
