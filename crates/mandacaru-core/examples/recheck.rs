//! TEMPORARY (deleted after use): the G6 conditioning row and the G15 engine rows of files already chosen.
//! `recheck XC V4_SET_FOLDER FILE...` (the symbol is read from the file; the reference is `<folder>/<Symbol>.parquet`).
use mandacaru_core::engine_check::{atom_energy, engine_rows_from, hydride_energy, SPACINGS};
use mandacaru_math::Context;
use mandacaru_paw::{
    record::PawDataset,
    validate::{record_gates::conditioning, report::Status},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    // One file may take at most RECHECK_BUDGET_S seconds (default 900): a file past it is a
    // fault row and the process ends, so a slow SCF never holds a lane until an outer kill.
    let budget = std::time::Duration::from_secs(
        std::env::var("RECHECK_BUDGET_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(900),
    );
    for path in &a[3..] {
        let (xc, folder, file) = (a[1].clone(), a[2].clone(), path.clone());
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(move || {
                let _ = sender.send(check(&xc, &folder, &file).map_err(|e| e.to_string()));
            })?;
        match receiver.recv_timeout(budget) {
            Ok(Ok(())) => {}
            Ok(Err(why)) => println!("RESULT {path} FAULTS 1 (error: {why})"),
            Err(_) => {
                println!(
                    "RESULT {path} FAULTS 1 (TIMEOUT: no result after {} s)",
                    budget.as_secs()
                );
                std::process::exit(0);
            }
        }
    }
    Ok(())
}

/// The rows of one file. An SCF that fails is an `Err` in the energies, a fault row of the G15
/// rows; the reference file's atoms are solved only when the file's own three converged (the
/// drift rows they feed are unevaluated otherwise).
fn check(xc: &str, folder: &str, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let folder = std::path::Path::new(folder);
    let ds = PawDataset::read(&ctx, std::path::Path::new(path))?;
    let symbol = ds.symbol.clone();
    let reference = PawDataset::read(&ctx, &folder.join(format!("{symbol}.parquet"))).ok();
    let mut faults = Vec::new();
    for row in conditioning(&ds)
        .into_iter()
        .filter(|r| r.check.contains("condition number"))
    {
        if row.status == Status::Fail {
            faults.push(row.line());
        }
        println!("RECHECK {symbol} {}", row.line());
    }
    // The atom is solved spacing by spacing and stops at the first failure: the remaining
    // spacings, the reference file and the hydride are then not solved (a fault row, at once).
    let mut e: Vec<Result<f64, String>> = Vec::new();
    for &spacing in &SPACINGS {
        let skipped = e.iter().any(|x| x.is_err());
        e.push(if skipped {
            Err("not solved: an earlier spacing failed".to_string())
        } else {
            atom_energy(&ctx, &ds, xc, spacing)
        });
    }
    let atoms_ok = e.iter().all(|x| x.is_ok());
    let h = if atoms_ok {
        let hydrogen = if ds.atomic_number == 1 {
            PawDataset::read(&ctx, std::path::Path::new(path))?
        } else {
            PawDataset::read(&ctx, &folder.join("H.parquet"))?
        };
        hydride_energy(&ctx, &ds, &hydrogen, xc)
    } else {
        Err("not solved: the atom did not converge".to_string())
    };
    println!("ENERGIES {symbol} {path} atoms {:?} hydride {:?}", e, h);
    let theirs = match reference.as_ref() {
        Some(r) if atoms_ok => Some(reference_energies(&ctx, r, &folder, xc)),
        _ => None,
    };
    for row in engine_rows_from(&e, theirs.as_deref(), &h) {
        if matches!(row.status, Status::Fail | Status::Unevaluated) {
            faults.push(row.line());
        }
        println!("RECHECK {symbol} {}", row.line());
    }
    println!(
        "RESULT {symbol} {path} {}",
        if faults.is_empty() {
            "CLEAN".to_string()
        } else {
            format!("FAULTS {}", faults.len())
        }
    );
    Ok(())
}

/// The atom energies of the reference file `<folder>/<Symbol>.parquet`, from a cache keyed by the
/// functional, the file's path, size and modification time (a text file in `RECHECK_CACHE`, default
/// `$TMPDIR`; never in the library folder). A reference file is solved once, however many files
/// are checked against it; a failed solve is not cached.
fn reference_energies(
    ctx: &Context,
    reference: &PawDataset,
    folder: &std::path::Path,
    xc: &str,
) -> Vec<Result<f64, String>> {
    let file = folder.join(format!("{}.parquet", reference.symbol));
    let meta = std::fs::metadata(&file).ok();
    let key = format!(
        "{xc}|{}|{}|{}",
        file.display(),
        meta.as_ref().map_or(0, |m| m.len()),
        meta.as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs())
    );
    let dir = std::env::var("RECHECK_CACHE")
        .or_else(|_| std::env::var("TMPDIR"))
        .unwrap_or_else(|_| "/tmp".to_string());
    let cache = std::path::Path::new(&dir).join("recheck_reference_cache.txt");
    if let Ok(text) = std::fs::read_to_string(&cache) {
        for line in text.lines() {
            if let Some((k, v)) = line.rsplit_once('=') {
                let values: Vec<f64> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if k == key && values.len() == SPACINGS.len() {
                    return values.into_iter().map(Ok).collect();
                }
            }
        }
    }
    let mut energies = Vec::new();
    for &spacing in &SPACINGS {
        let skipped = energies.iter().any(|x: &Result<f64, String>| x.is_err());
        energies.push(if skipped {
            Err("not solved: an earlier spacing failed".to_string())
        } else {
            atom_energy(ctx, reference, xc, spacing)
        });
    }
    if energies.iter().all(|x| x.is_ok()) {
        let values: Vec<String> = energies
            .iter()
            .map(|x| format!("{:?}", x.as_ref().unwrap()))
            .collect();
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&cache) {
            let _ = writeln!(f, "{key}={}", values.join(","));
        }
    }
    energies
}
