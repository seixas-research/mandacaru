//! TEMPORARY (deleted after use): the least change of the recipe that leaves every partial wave under the tail tolerance and every gate clean.
//! `harden SYMBOL XC RELATIVITY OUT.parquet [target=0.008] [steps=14]`
//! Order of attempts, each a recipe of the library with these fields laid over it: the construction variant (q_cut, Bessel
//! count), then the radii of the channels that are hard (raised 5 % at a time, until a sphere reaches a bond limit), and at
//! each radius the first reference of the empty channels, the second-reference offset and the third reference.
use mandacaru_core::engine_check::engine_rows;
use mandacaru_math::Context;
use mandacaru_paw::{
    diagnose::quality::partial_wave_tails,
    generate::build::{build, Error, Format},
    generate::generate_with_atom,
    generate::reference::solve_reference,
    generate::request::{resolve, Overrides},
    generate::search::{radii_of, Mode, Options},
    record::{Family, PawDataset},
    validate::report::{GateReport, Status},
};
use std::collections::BTreeMap;

/// The rows the library's clean rule counts as faults: a refusal, a waiver, an unevaluated check, and a reported row that has a threshold (the working spacing excepted).
fn faults(report: &GateReport) -> Vec<String> {
    report
        .rows
        .iter()
        .filter(|r| match r.status {
            Status::Fail | Status::Waived | Status::Unevaluated => true,
            Status::Reported => r.threshold.is_some() && !r.check.contains("working spacing"),
            _ => false,
        })
        .map(|r| r.line())
        .collect()
}

#[derive(Clone)]
struct Lever {
    table: BTreeMap<usize, f64>,
    anchor: Option<f64>,
    offset: Option<f64>,
    third: Option<f64>,
    q_cut: Option<f64>,
    n_bessel: Option<usize>,
    second: BTreeMap<usize, f64>,
    unitary: bool,
}

impl Lever {
    fn overrides(&self) -> Overrides {
        Overrides {
            cutoff_table: (!self.table.is_empty()).then(|| self.table.clone()),
            extra_anchor: self.anchor,
            energy_offset: self.offset,
            third_reference: self.third,
            q_cut: self.q_cut,
            n_bessel: self.n_bessel,
            second_reference: (!self.second.is_empty()).then(|| self.second.clone()),
            norm_deficit: self.unitary.then_some(Some(0.0)),
            rebasis: std::env::var("HARDEN_REBASIS")
                .ok()
                .and_then(|v| v.parse().ok()),
            third_valence_only: std::env::var("HARDEN_THIRD_VALENCE").ok().map(|v| v == "1"),
            ..Overrides::default()
        }
    }
}

/// The third-reference ladder of one lever: the gate build of every rung until one is clean. Returns whether the file was written clean and whether a sphere reached a bond limit.
fn ladder(
    ctx: &Context,
    id: [&str; 3],
    out: &std::path::Path,
    lever: &Lever,
    gate_builds: &mut usize,
    label: &str,
) -> Result<(bool, bool), Box<dyn std::error::Error>> {
    let mut limit = false;
    // far rungs first (more separated energies make less parallel partial waves), then the near ones; HARDEN_THIRDS overrides (comma list, `none` for no third)
    let rungs: Vec<Option<f64>> = match std::env::var("HARDEN_THIRDS") {
        Ok(list) => list
            .split(',')
            .map(|v| v.trim().parse::<f64>().ok())
            .collect(),
        Err(_) => [
            None,
            Some(3.0),
            Some(2.5),
            Some(4.0),
            Some(1.0),
            Some(1.5),
            Some(0.5),
            Some(2.0),
            Some(0.75),
            Some(0.25),
        ]
        .to_vec(),
    };
    for third in rungs {
        *gate_builds += 1;
        let lever = Lever {
            third,
            unitary: false,
            ..lever.clone()
        };
        let (recipe, pinned) = resolve(id[0], Family::PawLcao, id[1], id[2], lever.overrides())?;
        let result = build(
            ctx,
            &recipe,
            &Options {
                mode: Mode::Repair,
                pinned,
            },
            out,
            Format::Parquet,
            4,
            true,
            mandacaru_periodic::atom_scf::levels,
        );
        let rows: Vec<String> = match &result {
            Ok(built) => faults(&built.report),
            Err(Error::Gates(report)) => report
                .failures()
                .iter()
                .map(|r| r.line())
                .chain(faults(report))
                .collect(),
            Err(other) => vec![format!("ERROR {other}")],
        };
        // the engine check (G15) of a file the gates accept: the atom at 0.25, 0.20 and 0.15 A, its drift against the v4 file's, the hydride
        let mut rows = rows;
        if rows.is_empty() {
            if let Ok(folder) = std::env::var("HARDEN_V4") {
                let read = |name: &str| {
                    PawDataset::read(
                        ctx,
                        &std::path::Path::new(&folder).join(format!("{name}.parquet")),
                    )
                };
                let (own, reference, hydrogen) =
                    (PawDataset::read(ctx, out)?, read(id[0]).ok(), read("H")?);
                let hydrogen = if id[0] == "H" {
                    PawDataset::read(ctx, out)?
                } else {
                    hydrogen
                };
                for row in engine_rows(ctx, &own, reference.as_ref(), &hydrogen, id[1]) {
                    println!("ENGINE {}", row.line());
                    if matches!(row.status, Status::Fail | Status::Unevaluated) {
                        rows.push(row.line());
                    }
                }
            }
        }
        if rows.is_empty() {
            println!("CHOSEN {} {} third={third:?} {label}", id[0], id[1]);
            println!("BUILT {}", out.display());
            if let Ok(built) = &result {
                for line in built
                    .report
                    .lines()
                    .iter()
                    .filter(|l| l.contains("G3") || l.contains("G7") || l.contains("G8"))
                {
                    println!("ROW {line}");
                }
            }
            return Ok((true, limit));
        }
        println!("FAULTS third={third:?} {}", rows.join(" | "));
        if rows.iter().any(|r| r.contains("G8")) {
            limit = true;
        }
        // the rungs are tried while the first rung fails only on rows that depend on the rung
        let ladder_matter = |r: &String| {
            r.contains("condition number")
                || (r.contains("G15") && !r.contains("energy drift"))
                || r.contains("first reference to +3 Ha")
                || r.contains("second references")
                || r.contains("ERROR")
                || r.contains("G2")
        };
        if (third.is_none()
            && !rows.iter().all(|r| {
                r.contains("first reference to +3 Ha")
                    || r.contains("condition number")
                    || r.contains("G15")
            }))
            || !rows.iter().all(ladder_matter)
            || *gate_builds >= 60
        {
            break;
        }
    }
    Ok((false, limit))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let (mut target, mut steps) = (0.008_f64, 14usize);
    let mut hint: Option<String> = None;
    for a in &args[5..] {
        let (k, v) = a.split_once('=').ok_or("key=value")?;
        match k {
            "target" => target = v.parse()?,
            "steps" => steps = v.parse()?,
            "hint" => hint = Some(v.to_string()),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    let (sym, xc, rel) = (args[1].as_str(), args[2].as_str(), args[3].as_str());
    let out = std::path::Path::new(&args[4]);
    let ctx = Context::new(Some(2), 6usize << 30)?;
    let plain = Lever {
        table: BTreeMap::new(),
        anchor: None,
        offset: None,
        third: None,
        q_cut: None,
        n_bessel: None,
        second: BTreeMap::new(),
        unitary: false,
    };
    let (base, _) = resolve(sym, Family::PawLcao, xc, rel, plain.overrides())?;
    let atom = solve_reference(&ctx, &base)?;
    let first = generate_with_atom(&ctx, &base, &atom)?.dataset;
    let radii0 = radii_of(&first);
    let mut gate_builds = 0;
    if let Some(text) = hint {
        // ANCHOR/OFFSET/Q_CUT/N_BESSEL/TABLE/SECOND of the other functional's answer, tried first ('-' for none)
        let f: Vec<&str> = text.split('/').collect();
        let num = |i: usize| f.get(i).and_then(|v| v.parse::<f64>().ok());
        let table: BTreeMap<usize, f64> = f
            .get(4)
            .filter(|t| **t != "-")
            .map(|t| {
                t.split(',')
                    .map(|p| {
                        let (l, v) = p.split_once(':').expect("l:r");
                        (l.parse().expect("l"), v.parse().expect("r"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let second: BTreeMap<usize, f64> = f
            .get(5)
            .filter(|t| **t != "-")
            .map(|t| {
                t.split(',')
                    .map(|p| {
                        let (l, v) = p.split_once(':').expect("l:e");
                        (l.parse().expect("l"), v.parse().expect("e"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let lever = Lever {
            table,
            anchor: num(0),
            offset: num(1),
            third: None,
            q_cut: num(2),
            n_bessel: num(3).map(|v| v as usize),
            second,
            unitary: false,
        };
        println!("HINT {text}");
        let (chosen, _) = ladder(&ctx, [sym, xc, rel], out, &lever, &mut gate_builds, &format!("step=hint anchor={:?} offset={:?} q_cut={:?} n_bessel={:?} second={:?} table={:?} radii=hint", lever.anchor, lever.offset, lever.q_cut, lever.n_bessel, lever.second, lever.table))?;
        if chosen {
            return Ok(());
        }
    }
    let variants: [(Option<f64>, Option<usize>); 3] =
        [(None, None), (Some(8.13), None), (Some(8.13), Some(10))];
    for (q_cut, n_bessel) in variants {
        println!("VARIANT q_cut {q_cut:?} n_bessel {n_bessel:?}");
        let mut grown: BTreeMap<usize, usize> = BTreeMap::new();
        let mut prev_radii = radii0.clone();
        let table_of = |grown: &BTreeMap<usize, usize>| -> BTreeMap<usize, f64> {
            grown
                .iter()
                .map(|(&l, &n)| (l, radii0[&l] * 1.05_f64.powi(n as i32)))
                .collect()
        };
        for k in 0..=steps {
            let mut table = table_of(&grown);
            if k > 0 {
                // a table entry for an empty channel that takes the widest radius changes nothing: then every channel with electrons is raised
                let lever = Lever {
                    table: table.clone(),
                    q_cut,
                    n_bessel,
                    ..plain.clone()
                };
                let (probe, _) = resolve(sym, Family::PawLcao, xc, rel, lever.overrides())?;
                let now = radii_of(&generate_with_atom(&ctx, &probe, &atom)?.dataset);
                if now == prev_radii {
                    for (&l, channel) in &first.channels {
                        if channel.occupations.data().iter().any(|&o| o > 0.0) {
                            *grown.entry(l as usize).or_insert(0) += 1;
                        }
                    }
                    table = table_of(&grown);
                    let lever = Lever {
                        table: table.clone(),
                        q_cut,
                        n_bessel,
                        ..plain.clone()
                    };
                    let (probe, _) = resolve(sym, Family::PawLcao, xc, rel, lever.overrides())?;
                    prev_radii = radii_of(&generate_with_atom(&ctx, &probe, &atom)?.dataset);
                } else {
                    prev_radii = now;
                }
            }
            let mut raise_next: Vec<usize> = Vec::new();
            let mut sphere_limit = false;
            // the channels whose second wave is hard at the plain construction: their second reference is a lever too
            let hard_second: Vec<usize> = {
                let base = Lever {
                    table: table.clone(),
                    third: None,
                    q_cut,
                    n_bessel,
                    ..plain.clone()
                };
                let made = resolve(sym, Family::PawLcao, xc, rel, base.overrides())
                    .and_then(|(r, _)| generate_with_atom(&ctx, &r, &atom))
                    .or_else(|_| {
                        let unitary = Lever {
                            unitary: true,
                            ..base.clone()
                        };
                        resolve(sym, Family::PawLcao, xc, rel, unitary.overrides())
                            .and_then(|(r, _)| generate_with_atom(&ctx, &r, &atom))
                    });
                match made {
                    Ok(g) => partial_wave_tails(&ctx, &g.dataset)?
                        .iter()
                        .filter(|(key, &t)| key.1 == 1 && t > target)
                        .map(|(key, _)| key.0)
                        .collect(),
                    Err(_) => Vec::new(),
                }
            };
            let mut candidates: Vec<(Option<f64>, Option<f64>, BTreeMap<usize, f64>)> = Vec::new();
            for anchor in [None, Some(0.25), Some(0.5)] {
                for offset in [None, Some(0.75), Some(0.5), Some(1.5), Some(0.25)] {
                    candidates.push((anchor, offset, BTreeMap::new()));
                }
            }
            if !hard_second.is_empty() {
                for energy in [0.0, 0.25, 0.5, 1.0] {
                    for (anchor, offset) in [
                        (None, None),
                        (Some(0.25), None),
                        (None, Some(1.5)),
                        (Some(0.25), Some(1.5)),
                    ] {
                        candidates.push((
                            anchor,
                            offset,
                            hard_second.iter().map(|&l| (l, energy)).collect(),
                        ));
                    }
                }
            }
            {
                for (anchor, offset, second) in candidates {
                    let mut lever = Lever {
                        table: table.clone(),
                        anchor,
                        offset,
                        third: None,
                        q_cut,
                        n_bessel,
                        second: second.clone(),
                        unitary: false,
                    };
                    let g = match resolve(sym, Family::PawLcao, xc, rel, lever.overrides())
                        .and_then(|(r, _)| generate_with_atom(&ctx, &r, &atom))
                    {
                        Ok(g) => g,
                        Err(first_error) => {
                            // the search of the build retries at zero norm deficit: so does the evaluation of the tails
                            lever.unitary = true;
                            match resolve(sym, Family::PawLcao, xc, rel, lever.overrides())
                                .and_then(|(r, _)| generate_with_atom(&ctx, &r, &atom))
                            {
                                Ok(g) => g,
                                Err(e) => {
                                    println!("STEP {k} anchor {anchor:?} offset {offset:?} second {second:?}: generation refused: {first_error}; at zero norm deficit: {e}");
                                    continue;
                                }
                            }
                        }
                    };
                    let tails = partial_wave_tails(&ctx, &g.dataset)?;
                    let hard: Vec<(usize, usize, f64)> = tails
                        .iter()
                        .filter(|(_, &t)| t > target)
                        .map(|(k, &t)| (k.0, k.1, t))
                        .collect();
                    let worst = tails.values().fold(0.0_f64, |m, &t| m.max(t));
                    println!("STEP {k} anchor {anchor:?} offset {offset:?} second {second:?} radii {:?} worst {worst:.4} hard {hard:?}", radii_of(&g.dataset));
                    if anchor == Some(0.25) && offset.is_none() && second.is_empty() {
                        raise_next = hard.iter().map(|h| h.0).collect();
                    }
                    if !hard.is_empty() {
                        continue;
                    }
                    let (chosen, limit) = ladder(&ctx, [sym, xc, rel], out, &lever, &mut gate_builds, &format!("step={k} anchor={anchor:?} offset={offset:?} q_cut={q_cut:?} n_bessel={n_bessel:?} second={second:?} table={table:?} radii={:?}", radii_of(&g.dataset)))?;
                    if chosen {
                        return Ok(());
                    }
                    sphere_limit |= limit;
                    if gate_builds >= 60 {
                        println!("GAVE-UP after {gate_builds} gate builds");
                        return Ok(());
                    }
                }
            }
            if sphere_limit {
                println!("VARIANT-EXHAUSTED the sphere reached a bond limit");
                break;
            }
            for l in raise_next {
                if first.channels.contains_key(&(l as u32)) {
                    *grown.entry(l).or_insert(0) += 1;
                }
            }
            if grown.is_empty() {
                for l in radii0.keys() {
                    *grown.entry(*l).or_insert(0) += 1;
                }
            }
        }
    }
    println!("UNRESOLVED {sym} {xc}");
    Ok(())
}
