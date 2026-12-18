//! TEMPORARY (deleted after use): the partial-wave tails above 900 eV of one element over a grid of radius factors and second-reference offsets.
//! `scan SYMBOL XC RELATIVITY factors=1.0,1.1 offsets=1.0,0.5 [ls=0,1]` (factors scale the radii of the listed channels, all by default)
use mandacaru_math::Context;
use mandacaru_paw::{
    diagnose::quality::partial_wave_tails,
    generate::generate_with_atom,
    generate::reference::solve_reference,
    generate::request::{resolve, Overrides},
    generate::search::radii_of,
    record::Family,
};
use std::collections::BTreeMap;

fn list(text: &str) -> Vec<f64> {
    text.split(',')
        .map(|v| v.parse().expect("number"))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let (mut factors, mut offsets, mut ls) = (vec![1.0], vec![f64::NAN], Vec::<usize>::new());
    let (mut nbs, mut qcuts, mut anchors) = (vec![0.0], vec![0.0], vec![f64::NAN]);
    for a in &args[4..] {
        let (k, v) = a.split_once('=').ok_or("key=value")?;
        match k {
            "factors" => factors = list(v),
            "offsets" => offsets = list(v),
            "nb" => nbs = list(v),
            "qcut" => qcuts = list(v),
            "anchor" => anchors = list(v),
            "ls" => ls = list(v).into_iter().map(|x| x as usize).collect(),
            other => return Err(format!("unknown option {other}").into()),
        }
    }
    let ctx = Context::new(Some(2), 6usize << 30)?;
    let (base, _) = resolve(
        &args[1],
        Family::PawLcao,
        &args[2],
        &args[3],
        Overrides::default(),
    )?;
    let atom = solve_reference(&ctx, &base)?;
    let first = generate_with_atom(&ctx, &base, &atom)?.dataset;
    let radii = radii_of(&first);
    for &offset in &offsets {
        for &nb in &nbs {
            for &qc in &qcuts {
                for &an in &anchors {
                    for &f in &factors {
                        let table: BTreeMap<usize, f64> = radii
                            .iter()
                            .filter(|(l, _)| ls.is_empty() || ls.contains(l))
                            .map(|(&l, &r)| (l, r * f))
                            .collect();
                        let mut o = Overrides {
                            cutoff_table: Some(table.clone()),
                            ..Overrides::default()
                        };
                        if offset.is_finite() {
                            o.energy_offset = Some(offset);
                        }
                        if nb > 0.0 {
                            o.n_bessel = Some(nb as usize);
                        }
                        if qc > 0.0 {
                            o.q_cut = Some(qc);
                        }
                        if an.is_finite() {
                            o.extra_anchor = Some(an);
                        }
                        let (recipe, _) =
                            resolve(&args[1], Family::PawLcao, &args[2], &args[3], o)?;
                        let line = match generate_with_atom(&ctx, &recipe, &atom) {
                            Ok(g) => {
                                let tails = partial_wave_tails(&ctx, &g.dataset)?;
                                let worst = tails.values().fold(0.0_f64, |m, &t| m.max(t));
                                let hard = tails
                                    .iter()
                                    .filter(|(_, &t)| t > 0.005)
                                    .map(|(k, &t)| format!("l{}w{}:{t:.4}", k.0, k.1))
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                let rs = radii_of(&g.dataset)
                                    .iter()
                                    .map(|(l, r)| format!("{l}:{r:.2}"))
                                    .collect::<Vec<_>>()
                                    .join(",");
                                format!("worst {worst:.4} radii {rs} hard [{hard}]")
                            }
                            Err(e) => format!("ERR {e}"),
                        };
                        println!(
                            "{} f={f:.3} offset={offset:.2} nb={nb} qcut={qc} anchor={an} {line}",
                            args[1]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
