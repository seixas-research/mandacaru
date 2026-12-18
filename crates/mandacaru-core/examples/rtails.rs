//! TEMPORARY (deleted after use): the spectral weight above the wave vector of 500/900/1400 eV of every projector and of the short-range local potential.
use mandacaru_math::Context;
use mandacaru_paw::{
    data::Species,
    reciprocal_tables::{SpeciesTables, TableOptions},
    record::PawDataset,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let qs: Vec<f64> = [500.0, 900.0, 1400.0]
        .iter()
        .map(|ev: &f64| (2.0 * ev / 27.211_386_245_988_f64).sqrt())
        .collect();
    for path in std::env::args().skip(1) {
        let ds = PawDataset::read(&ctx, std::path::Path::new(&path))?;
        let species = Species::from_dataset(&ctx, &ds, false, true)?;
        let tables = SpeciesTables::new(&ctx, &species, 0.5, &TableOptions::default())?;
        println!("FILE {path}");
        for p in &tables.projectors {
            let w: Vec<String> = qs
                .iter()
                .map(|&q| format!("{:.2e}", p.table.weight_above(q).unwrap()))
                .collect();
            println!(
                "  projector l={} i={} weight above 500/900/1400 eV = {}",
                p.l,
                p.index,
                w.join(" ")
            );
        }
        let w: Vec<String> = qs
            .iter()
            .map(|&q| format!("{:.2e}", tables.local.weight_above(q).unwrap()))
            .collect();
        println!(
            "  v_sr local weight above 500/900/1400 eV = {} (norm {:.3e})",
            w.join(" "),
            tables.local.norm()
        );
    }
    Ok(())
}
