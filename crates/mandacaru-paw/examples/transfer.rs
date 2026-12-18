//! The G-transfer tool (T0): the frozen-core PAW atom by radial SCF against the all-electron
//! atom, for one dataset file.
//!
//! `transfer FILE.parquet [exact|linear|levels] [STRIDE]`
//!
//! * `exact` (default): the excitation, ionization and attachment energies of the tabulated
//!   configurations of the element with the crystal's exact one-center terms, PAW minus
//!   all-electron, in meV, with the terms of the Janak integral.
//! * `linear`: the same with the dataset's linearized one-center terms only.
//! * `levels`: the reference atom's levels against the stored reference energies.
//!
//! Run it from a scratch folder: the all-electron atom writes nothing, but nothing here needs the
//! repository as its working directory.
use mandacaru_math::Context;
use mandacaru_paw::{record::PawDataset, validate::transfer};

const HARTREE_MEV: f64 = 27_211.386_245_988;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .ok_or("usage: transfer FILE.parquet [exact|linear|levels] [STRIDE]")?;
    let mode = args.get(2).map_or("exact", String::as_str);
    let stride: usize = args.get(3).map_or(Ok(transfer::STRIDE), |s| s.parse())?;
    let ctx = Context::new(Some(2), 3usize << 30)?;
    let ds = PawDataset::read(&ctx, std::path::Path::new(path))?;
    if mode == "levels" {
        let atom = transfer::RadialAtom::new(&ctx, &ds, true, stride)?;
        let core = ds.core_states.as_ref().map_or(0, |c| c.len());
        let out = atom.solve(&ctx, &atom.reference_shells())?;
        for level in &out.levels {
            let channel = &ds.channels[&level.l];
            let first = level.l
                + 1
                + ds.core_states
                    .as_ref()
                    .map_or(0, |c| c.iter().filter(|s| s.l == level.l).count() as u32);
            let stored = channel.reference_energies.data()[(level.n - first) as usize];
            println!(
                "n={} l={} f={}: {:.6} Ha, stored {:.6}, difference {:.3e}",
                level.n,
                level.l,
                level.electrons,
                level.energy,
                stored,
                level.energy - stored
            );
        }
        println!("{} iterations, {core} core shells", out.iterations);
        return Ok(());
    }
    println!(
        "{} ({mode}, stride {stride}): meV, PAW minus all-electron",
        ds.symbol
    );
    for row in transfer::transfer(&ctx, &ds, mode == "exact", stride)? {
        let t = &row.terms;
        println!(
            "{}: AE {:.2}, PAW {:.2}, error {:.2}{}",
            row.label,
            row.all_electron * HARTREE_MEV,
            row.paw * HARTREE_MEV,
            row.error * HARTREE_MEV,
            if row.bound {
                ""
            } else {
                "  (final configuration unbound: no measurement)"
            }
        );
        println!(
            "    terms: kinetic {:.2} ion {:.2} coupling {:.2} hartree {:.2} compensation {:.2} xc {:.2} one-center hartree {:.2} one-center xc {:.2}",
            t.kinetic * HARTREE_MEV, t.ion * HARTREE_MEV, t.coupling * HARTREE_MEV, t.hartree * HARTREE_MEV,
            t.compensation * HARTREE_MEV, t.xc * HARTREE_MEV, t.onecenter_hartree * HARTREE_MEV, t.onecenter_xc * HARTREE_MEV
        );
    }
    Ok(())
}
