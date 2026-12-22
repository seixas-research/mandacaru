//! PAW-LCAO candidate orchestration (scratch driver of the plan lane; JSONL in, JSONL out, resumable).
//!
//! `paw_orchestrate CANDIDATES.jsonl RESULTS.jsonl OUTDIR [shard=I/N] [threads=T]`
//!
//! A candidate is one JSON object per line:
//! `{"id":"Cu_nd0","symbol":"Cu","xc":"pbe","relativity":"scalar","mode":"repair|flag|nogate","opts":["norm_deficit=0.0","extra_anchor=0.1"]}`
//! where `opts` use the option syntax of `generate_gates`. The resume key of a candidate is the
//! SHA-256 of its canonical line; a key already present in RESULTS is skipped. One result line
//! holds the id, the key, the status (`BUILT`, `WRITTEN`, `REFUSED`, `ERROR`), the wall seconds,
//! the file path and SHA-256, and the gate rows (all of them for a written file, the refusing
//! ones for a refusal). "Gate-fast" is `mode=nogate`: generate, write, validate; no transfer
//! gate, no geometry gate and no solid gate.
use mandacaru_math::{sha256::sha256, Context};
use mandacaru_paw::{
    generate::{
        build::{build, build_at_library_stride, Error, Format},
        generate_with_atom,
        reference::solve_reference,
        request::{resolve, Overrides},
        search::{Mode, Options},
    },
    record::{Family, WriteSpec},
    validate::{validate, Options as VOptions},
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
    time::Instant,
};

type Failure = Box<dyn std::error::Error>;

fn table(text: &str) -> Result<BTreeMap<usize, f64>, Failure> {
    text.split(',')
        .map(|p| {
            let (l, v) = p.split_once(':').ok_or("expected l:value")?;
            Ok((l.parse()?, v.parse()?))
        })
        .collect()
}

/// The radius and wave-vector cutoff of every channel of a file, `l:r_cut/q_cut` (Bohr, Bohr^-1).
fn stored_cutoffs(dataset: &mandacaru_paw::record::PawDataset) -> String {
    dataset
        .channels
        .iter()
        .map(|(l, c)| format!("l{l}:rc={}/q={}", c.r_cut, c.q_cut))
        .collect::<Vec<_>>()
        .join(" ")
}

fn subshells(text: &str) -> Result<Vec<(usize, usize)>, Failure> {
    if text == "none" {
        return Ok(Vec::new());
    }
    text.split(',')
        .map(|p| {
            let (n, l) = p.split_once(':').ok_or("expected n:l")?;
            Ok((n.parse()?, l.parse()?))
        })
        .collect()
}

/// One `key=value` option laid over `overrides`; returns the `stride` when that is the key.
fn apply(overrides: &mut Overrides, key: &str, value: &str) -> Result<(), Failure> {
    match key {
        "third_reference" => overrides.third_reference = Some(value.parse()?),
        "cutoff" => overrides.cutoff_table = Some(table(value)?),
        "r_cut_local" => overrides.r_cut_local = Some(value.parse()?),
        "empty" => {
            overrides.empty_channels = Some(
                value
                    .split(',')
                    .map(|x| x.parse())
                    .collect::<Result<_, _>>()?,
            )
        }
        "empty_radius" => overrides.empty_radius = Some(value.parse()?),
        "comp_radius" => overrides.compensation_radius = Some(value.parse()?),
        "core_radius" => overrides.core_radius = Some(value.parse()?),
        "nlcc_radius" => {
            overrides.nlcc = Some(mandacaru_paw::generate::recipe::Nlcc::Radius(
                value.parse()?,
            ))
        }
        "nlcc_off" => overrides.nlcc = Some(mandacaru_paw::generate::recipe::Nlcc::Off),
        "extra_anchor" => overrides.extra_anchor = Some(value.parse()?),
        "energy_offset" => overrides.energy_offset = Some(value.parse()?),
        "local_shift" => overrides.local_shift = Some(value.parse()?),
        "n_bessel" => overrides.n_bessel = Some(value.parse()?),
        "semicore" => overrides.semicore_subshells = Some(subshells(value)?),
        "frozen" => overrides.frozen_subshells = Some(subshells(value)?),
        "norm_deficit" => overrides.norm_deficit = Some(Some(value.parse()?)),
        "q_cut" => overrides.q_cut = Some(value.parse()?),
        "q_cut_l" => overrides.q_cut_by_l = Some(table(value)?),
        "r_cut" => {
            overrides.r_cut = Some(mandacaru_paw::generate::recipe::Cutoffs::PerChannel(table(
                value,
            )?))
        }
        "rebasis" => overrides.rebasis = Some(value.parse()?),
        "third_valence" => overrides.third_valence_only = Some(value == "1"),
        "extra_l" => overrides.extra_l = Some(value.parse()?),
        "second" => overrides.second_reference = Some(table(value)?),
        "refconf" => {
            overrides.reference_configuration = Some(
                value
                    .split(',')
                    .map(|p| {
                        let f: Vec<&str> = p.split(':').collect();
                        if f.len() != 3 {
                            return Err("expected n:l:occupation".into());
                        }
                        Ok(((f[0].parse()?, f[1].parse()?), f[2].parse()?))
                    })
                    .collect::<Result<_, Failure>>()?,
            )
        }
        "stride" => {}
        other => return Err(format!("unknown option {other}").into()),
    }
    Ok(())
}

/// The `stride=` option; `None` builds at the library strides (4, 2, 1 on a read-back refusal).
fn stride_of(opts: &[String]) -> Option<usize> {
    opts.iter()
        .find_map(|o| o.strip_prefix("stride=").and_then(|v| v.parse().ok()))
}

struct Outcome {
    status: &'static str,
    rows: Vec<String>,
    detail: String,
}

fn run(ctx: &Context, candidate: &Value, out: &Path) -> Result<Outcome, Failure> {
    let text = |k: &str| candidate[k].as_str().ok_or_else(|| format!("missing {k}"));
    let opts: Vec<String> = candidate["opts"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let mut overrides = Overrides::default();
    for o in &opts {
        let (k, v) = o.split_once('=').unwrap_or((o.as_str(), ""));
        apply(&mut overrides, k, v)?;
    }
    let stride_opt = stride_of(&opts);
    let stride = stride_opt.unwrap_or(4);
    let (recipe, pinned) = resolve(
        text("symbol")?,
        Family::PawLcao,
        text("xc")?,
        text("relativity")?,
        overrides,
    )?;
    let mode = candidate["mode"].as_str().unwrap_or("repair");
    if mode == "nogate" {
        let atom = solve_reference(ctx, &recipe)?;
        let dataset = generate_with_atom(ctx, &recipe, &atom)?.dataset;
        dataset.write(
            ctx,
            out,
            &WriteSpec {
                stride,
                codec: mandacaru_parquet::Codec::Zstd,
            },
        )?;
        let report = validate(
            ctx,
            &dataset,
            &VOptions {
                atom_solver: Some(mandacaru_periodic::atom_scf::levels),
                ..Default::default()
            },
        )?;
        let status = if report.passed() {
            "WRITTEN"
        } else {
            "WRITTEN_FAILING"
        };
        return Ok(Outcome {
            status,
            rows: report.lines(),
            detail: format!(
                "stored {} | {}",
                stored_cutoffs(&dataset),
                report
                    .failures()
                    .iter()
                    .map(|r| r.line())
                    .collect::<Vec<_>>()
                    .join(" | ")
            ),
        });
    }
    let options = Options {
        mode: if mode == "flag" {
            Mode::Flag
        } else {
            Mode::Repair
        },
        pinned,
    };
    let built = match stride_opt {
        Some(stride) => build(
            ctx,
            &recipe,
            &options,
            out,
            Format::Parquet,
            stride,
            true,
            mandacaru_periodic::atom_scf::levels,
        ),
        None => build_at_library_stride(
            ctx,
            &recipe,
            &options,
            out,
            Format::Parquet,
            true,
            mandacaru_periodic::atom_scf::levels,
        ),
    };
    match built {
        Ok(built) => Ok(Outcome {
            status: "BUILT",
            rows: built.report.lines(),
            detail: format!("stored {}", stored_cutoffs(&built.loaded)),
        }),
        Err(Error::Gates(report)) => Ok(Outcome {
            status: "REFUSED",
            rows: report.lines(),
            detail: report.refusal(),
        }),
        Err(other) => Ok(Outcome {
            status: "ERROR",
            rows: Vec::new(),
            detail: other.to_string(),
        }),
    }
}

fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        return Err(
            "usage: paw_orchestrate CANDIDATES.jsonl RESULTS.jsonl OUTDIR [shard=I/N] [threads=T]"
                .into(),
        );
    }
    let (mut shard, mut shards, mut threads) = (0usize, 1usize, 1usize);
    for a in &args[4..] {
        match a.split_once('=') {
            Some(("shard", v)) => {
                let (i, n) = v.split_once('/').ok_or("shard=I/N")?;
                (shard, shards) = (i.parse()?, n.parse()?);
            }
            Some(("threads", v)) => threads = v.parse()?,
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let (candidates, results, outdir) = (&args[1], &args[2], Path::new(&args[3]));
    fs::create_dir_all(outdir)?;
    let done: BTreeSet<String> = fs::read_to_string(results)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| v["key"].as_str().map(String::from))
        .collect();
    let ctx = Context::new(Some(threads), 3usize << 30)?;
    for (n, line) in fs::read_to_string(candidates)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
    {
        if n % shards != shard {
            continue;
        }
        let candidate: Value = serde_json::from_str(line)?;
        let key = sha256(candidate.to_string().as_bytes());
        if done.contains(&key) {
            continue;
        }
        let id = candidate["id"].as_str().unwrap_or("candidate");
        let path = outdir.join(format!("{id}.parquet"));
        let clock = Instant::now();
        let outcome = run(&ctx, &candidate, &path).unwrap_or_else(|e| Outcome {
            status: "ERROR",
            rows: Vec::new(),
            detail: e.to_string(),
        });
        let sha = fs::read(&path).map(|b| sha256(&b)).ok();
        let record = json!({
            "id": id, "key": key, "status": outcome.status, "seconds": clock.elapsed().as_secs_f64(),
            "path": path.display().to_string(), "file_sha256": sha, "rows": outcome.rows,
            "detail": outcome.detail, "candidate": candidate,
        });
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(results)?;
        writeln!(file, "{record}")?;
        println!(
            "{id} {} {:.1}s",
            outcome.status,
            clock.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
