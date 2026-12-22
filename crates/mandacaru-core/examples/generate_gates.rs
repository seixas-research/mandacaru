//! TEMPORARY (deleted after use): generate one PAW-LCAO file with the library's builder and print every gate row of a refusal.
//! `generate_gates SYMBOL XC RELATIVITY OUT.parquet [third_reference=E] [rebasis=1] [cutoff=l:r,...] [second=l:e,...]`
use mandacaru_math::Context;
use mandacaru_paw::{
    generate::build::{build, Error, Format},
    generate::request::{resolve, Overrides},
    generate::search::{Mode, Options},
    record::Family,
};
use std::collections::BTreeMap;

fn table(text: &str) -> BTreeMap<usize, f64> {
    text.split(',')
        .map(|p| {
            let (l, v) = p.split_once(':').expect("l:value");
            (l.parse().expect("l"), v.parse().expect("value"))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let mut overrides = Overrides::default();
    let mut flag = false;
    let mut nogate = false;
    let mut stride = 4usize;
    for a in &args[5..] {
        let (k, v) = a.split_once('=').unwrap_or((a.as_str(), ""));
        match k {
            "third_reference" => overrides.third_reference = Some(v.parse()?),
            "cutoff" => overrides.cutoff_table = Some(table(v)),
            "r_cut_local" => overrides.r_cut_local = Some(v.parse()?),
            "mode_flag" => flag = true,
            "nogate" => nogate = true,
            "stride" => stride = v.parse()?,
            "empty" => {
                overrides.empty_channels =
                    Some(v.split(',').map(|x| x.parse().expect("l")).collect())
            }
            // "n:l:occupation,...": occupancies laid over the ground-state configuration
            "refconf" => {
                overrides.reference_configuration = Some(
                    v.split(',')
                        .map(|p| {
                            let f: Vec<&str> = p.split(':').collect();
                            (
                                (f[0].parse().expect("n"), f[1].parse().expect("l")),
                                f[2].parse().expect("occupation"),
                            )
                        })
                        .collect(),
                )
            }
            "empty_radius" => overrides.empty_radius = Some(v.parse()?),
            "comp_radius" => overrides.compensation_radius = Some(v.parse()?),
            "core_radius" => overrides.core_radius = Some(v.parse()?),
            "nlcc_radius" => {
                overrides.nlcc = Some(mandacaru_paw::generate::recipe::Nlcc::Radius(v.parse()?))
            }
            "nlcc_off" => overrides.nlcc = Some(mandacaru_paw::generate::recipe::Nlcc::Off),
            "extra_anchor" => overrides.extra_anchor = Some(v.parse()?),
            "energy_offset" => overrides.energy_offset = Some(v.parse()?),
            "local_shift" => overrides.local_shift = Some(v.parse()?),
            "n_bessel" => overrides.n_bessel = Some(v.parse()?),
            // "none" or "n:l,n:l": the filled core subshells generated into the valence
            "semicore" => {
                overrides.semicore_subshells = Some(if v == "none" {
                    Vec::new()
                } else {
                    v.split(',')
                        .map(|p| {
                            let (n, l) = p.split_once(':').expect("n:l");
                            (n.parse().expect("n"), l.parse().expect("l"))
                        })
                        .collect()
                })
            }
            // "none" or "n:l,n:l": the subshells frozen into the core (the lanthanides' 4f)
            "frozen" => {
                overrides.frozen_subshells = Some(if v == "none" {
                    Vec::new()
                } else {
                    v.split(',')
                        .map(|p| {
                            let (n, l) = p.split_once(':').expect("n:l");
                            (n.parse().expect("n"), l.parse().expect("l"))
                        })
                        .collect()
                })
            }
            "norm_deficit" => overrides.norm_deficit = Some(Some(v.parse()?)),
            "q_cut" => overrides.q_cut = Some(v.parse()?),
            "rebasis" => overrides.rebasis = Some(v.parse()?),
            "third_valence" => overrides.third_valence_only = Some(v == "1"),
            "extra_l" => overrides.extra_l = Some(v.parse()?),
            "second" => overrides.second_reference = Some(table(v)),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    let (recipe, pinned) = resolve(&args[1], Family::PawLcao, &args[2], &args[3], overrides)?;
    let ctx = Context::new(Some(2), 6usize << 30)?;
    if nogate {
        // the construction as it is, without the build's gates or repairs: written whatever the gates say, every row printed
        use mandacaru_paw::{
            generate::{generate_with_atom, reference::solve_reference},
            record::WriteSpec,
            validate::{validate, Options as VOptions},
        };
        let atom = solve_reference(&ctx, &recipe)?;
        let dataset = generate_with_atom(&ctx, &recipe, &atom)?.dataset;
        let out = std::path::Path::new(&args[4]);
        dataset.write(
            &ctx,
            out,
            &WriteSpec {
                stride,
                codec: mandacaru_parquet::Codec::Zstd,
            },
        )?;
        let report = validate(
            &ctx,
            &dataset,
            &VOptions {
                atom_solver: Some(mandacaru_periodic::atom_scf::levels),
                ..Default::default()
            },
        )?;
        println!("WRITTEN {}", out.display());
        for line in report.lines() {
            println!("ROW {line}");
        }
        return Ok(());
    }
    let options = Options {
        mode: if flag { Mode::Flag } else { Mode::Repair },
        pinned,
    };
    let out = std::path::Path::new(&args[4]);
    match build(
        &ctx,
        &recipe,
        &options,
        out,
        Format::Parquet,
        stride,
        true,
        mandacaru_periodic::atom_scf::levels,
    ) {
        Ok(built) => {
            println!("BUILT {}", out.display());
            for line in built
                .report
                .lines()
                .iter()
                .filter(|l| l.contains("G3") || l.contains("G7"))
            {
                println!("ROW {line}");
            }
        }
        Err(Error::Gates(report)) => {
            println!("REFUSED {}", report.refusal());
            for line in report.lines() {
                println!("ROW {line}");
            }
        }
        Err(other) => println!("ERROR {other}"),
    }
    Ok(())
}
