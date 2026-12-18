//! TEMPORARY (deleted after use): kinetic energy above the wave vector of 340/500/900/1400 eV of every partial wave of every file.
use mandacaru_math::Context;
use mandacaru_paw::{diagnose::quality::kinetic_above, record::PawDataset};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let cuts_ev = [340.0, 500.0, 900.0, 1400.0];
    for path in std::env::args().skip(1) {
        let ds = PawDataset::read(&ctx, std::path::Path::new(&path))?;
        println!("FILE {path}");
        for (&l, c) in &ds.channels {
            for i in 0..c.residual_kinetic.data().len() {
                let occ = c.occupations.data().get(i).copied().unwrap_or(0.) > 0.;
                let mut cells = Vec::new();
                for ev in cuts_ev {
                    let q = (2.0 * ev / 27.211_386_245_988_f64).sqrt();
                    cells.push(format!(
                        "{:.4}",
                        kinetic_above(&ctx, &ds, l as usize, i, q)?
                    ));
                }
                println!(
                    "  l={l} i={i} {} e={:+.2} above[340,500,900,1400 eV]={}",
                    if occ { "occ" } else { "scat" },
                    c.reference_energies.data()[i],
                    cells.join(" ")
                );
            }
        }
    }
    Ok(())
}
