//! TEMPORARY (calibration of G-solid): the atom-to-solid transfer of dataset files.
//! `solid STRENGTH START_SCALE FILE...` (the wall starts at START_SCALE times the file's largest
//! augmentation radius), PAW minus all-electron in eV, with the stored atom energies.
use mandacaru_math::Context;
use mandacaru_paw::{
    record::PawDataset,
    validate::solid::{self, GATE_STRIDE},
};

const EV: f64 = 27.211_386_245_988;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let strength: f64 = a[1].parse()?;
    let (scaled, number) = match a[2].strip_prefix('x') {
        Some(v) => (true, v.parse::<f64>()?),
        None => (false, a[2].parse::<f64>()?),
    };
    let ctx = Context::new(Some(2), 3usize << 30)?;
    for path in &a[3..] {
        if let Err(e) = one(&ctx, path, strength, scaled, number) {
            println!("SOLID {path} ERROR {e}");
        }
    }
    Ok(())
}

fn one(
    ctx: &Context,
    path: &str,
    strength: f64,
    scaled: bool,
    number: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    {
        let ds = PawDataset::read(ctx, std::path::Path::new(path))?;
        let Some(cfg) = solid::solid_configuration(&ds.symbol) else {
            println!("SOLID {path} no configuration");
            return Ok(());
        };
        let start = if scaled {
            solid::wall_start(&ds) * number
        } else {
            number
        };
        let h0 = ds.step();
        let mut worst = 0f64;
        for ch in ds.channels.values() {
            let rank = ch.projectors.len();
            for i in 0..rank {
                for j in 0..rank {
                    let q: f64 = h0
                        * (0..ds.r.as_slice().len())
                            .map(|k| {
                                ch.ae_waves[i].as_slice()[k] * ch.ae_waves[j].as_slice()[k]
                                    - ch.pseudo_waves[i].as_slice()[k]
                                        * ch.pseudo_waves[j].as_slice()[k]
                            })
                            .sum::<f64>();
                    worst = worst.max((q - ch.overlap_correction.data()[i * rank + j]).abs());
                    if i == j {
                        let n = ds.r.as_slice().len();
                        let last =
                            ds.r.as_slice()
                                .iter()
                                .zip(
                                    ch.ae_waves[i]
                                        .as_slice()
                                        .iter()
                                        .zip(ch.pseudo_waves[i].as_slice()),
                                )
                                .rposition(|(_, (a, p))| (a - p).abs() > 1e-6)
                                .map_or(0., |k| ds.r.as_slice()[k]);
                        let q2: f64 = h0
                            * (0..n)
                                .map(|k| {
                                    let r = ds.r.as_slice()[k];
                                    r * r
                                        * (ch.ae_waves[i].as_slice()[k].powi(2)
                                            - ch.pseudo_waves[i].as_slice()[k].powi(2))
                                })
                                .sum::<f64>();
                        println!("QDIAG2 with r^2: {q2:.6}");
                        println!(
                            "QDIAG n {} i {i}: tables {q:.5} stored {:.5} (points {n}, ae-ps differ out to {last:.3} Bohr)",
                            ch.n, ch.overlap_correction.data()[i * rank + j]
                        );
                    }
                }
            }
        }
        println!("QCHECK {path} max |q_ij(tables) - overlap_correction| = {worst:.3e}");
        let t = solid::transfer_to(ctx, &ds, &cfg, strength, start, GATE_STRIDE)?;
        println!(
            "SOLID {path} {} R {:.3} lambda {strength}: AE {:.4} eV, PAW {:.4} eV, error {:.2} meV (wall part {:.4} eV) reference_valence {:.4} eV atom_total {:.4}",
            ds.symbol, t.start, t.all_electron * EV, t.paw * EV, t.error * EV * 1000., t.wall_part * EV,
            ds.energies.get("reference_valence").copied().unwrap_or(f64::NAN) * EV,
            ds.energies.get("atom_total").copied().unwrap_or(f64::NAN) * EV,
        );
    }
    Ok(())
}
