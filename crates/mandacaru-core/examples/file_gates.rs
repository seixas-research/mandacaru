//! TEMPORARY (deleted after use): the G3 and G7 rows of installed PAW files, with the j branches.
//! `file_gates FILE...`
use mandacaru_math::Context;
use mandacaru_paw::{
    record::PawDataset,
    validate::{validate, Options},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 6usize << 30)?;
    for path in std::env::args().skip(1) {
        let ds = PawDataset::read(&ctx, std::path::Path::new(&path))?;
        let report = validate(&ctx, &ds, &Options::default())?;
        for line in report.lines().iter().filter(|l| {
            l.starts_with("G3")
                || l.contains("G3 ")
                || l.contains("G2 ")
                || l.contains("G6 ")
                || l.contains("G7 ")
        }) {
            println!("{} {line}", path.rsplit('/').nth(1).unwrap_or(""));
        }
        println!("DONE {path}");
    }
    Ok(())
}
