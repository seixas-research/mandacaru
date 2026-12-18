//! TEMPORARY census (deleted after use): the residual kinetic energy above q_cut of every partial wave
//! (occupied and scattering references) of every file of the given folders.
use mandacaru_math::Context;
use mandacaru_paw::record::PawDataset;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(1), 2usize << 30)?;
    for root in std::env::args().skip(1) {
        let mut files: Vec<_> = std::fs::read_dir(&root)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "parquet"))
            .collect();
        files.sort();
        for path in files {
            let ds = match PawDataset::read(&ctx, &path) {
                Ok(ds) => ds,
                Err(e) => {
                    println!("ERR {} {e}", path.display());
                    continue;
                }
            };
            let mut worst_occ = 0f64;
            let mut worst_scat = 0f64;
            let mut detail = String::new();
            for (&l, c) in &ds.channels {
                let occ = c.occupations.data();
                let res = c.residual_kinetic.data();
                let en = c.reference_energies.data();
                for i in 0..res.len() {
                    let occupied = occ.get(i).is_some_and(|&q| q > 0.);
                    if occupied {
                        worst_occ = worst_occ.max(res[i]);
                    } else {
                        worst_scat = worst_scat.max(res[i]);
                    }
                    detail.push_str(&format!(
                        " l{l}[{i}]{}{:+.2}:{:.4}",
                        if occupied { "o" } else { "s" },
                        en.get(i).copied().unwrap_or(f64::NAN),
                        res[i]
                    ));
                }
            }
            println!(
                "{} {} occ={worst_occ:.4} scat={worst_scat:.4} q_cut={:.2} |{detail}",
                root.rsplit('/').next().unwrap_or(""),
                ds.symbol,
                ds.channels
                    .values()
                    .next()
                    .map(|c| c.q_cut)
                    .unwrap_or(f64::NAN)
            );
        }
    }
    Ok(())
}
