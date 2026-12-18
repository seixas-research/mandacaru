//! TEMPORARY (deleted after use): the G6 conditioning row and the G15 engine rows of files already chosen.
//! `recheck XC V4_SET_FOLDER FILE...` (the symbol is read from the file; the reference is `<folder>/<Symbol>.parquet`).
use mandacaru_core::engine_check::{atom_energies, engine_rows, hydride_energy};
use mandacaru_math::Context;
use mandacaru_paw::{
    record::PawDataset,
    validate::{record_gates::conditioning, report::Status},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let (xc, folder) = (a[1].as_str(), std::path::Path::new(&a[2]));
    let hydrogen_v4 = PawDataset::read(&ctx, &folder.join("H.parquet"))?;
    for path in &a[3..] {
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
        let hydrogen = if ds.atomic_number == 1 {
            PawDataset::read(&ctx, std::path::Path::new(path))?
        } else {
            PawDataset::read(&ctx, &folder.join("H.parquet"))?
        };
        let _ = &hydrogen_v4;
        {
            let e = atom_energies(&ctx, &ds, xc);
            let h = hydride_energy(&ctx, &ds, &hydrogen, xc);
            println!("ENERGIES {symbol} {path} atoms {:?} hydride {:?}", e, h);
        }
        for row in engine_rows(&ctx, &ds, reference.as_ref(), &hydrogen, xc) {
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
    }
    Ok(())
}
