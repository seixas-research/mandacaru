//! TEMPORARY (deleted after use): what the engine reads from a PAW-LCAO file: the radial overlap of the DZP shells of each l
//! (plain and with the PAW overlap correction), their extent and tails, and the spectral weight above 500/900/1400 eV of
//! every field (projectors, short-range local potential, smooth core, shells).
use mandacaru_math::{spline::simpson, Context};
use mandacaru_paw::{
    basis_recipe::{species, Recipe},
    data::Species,
    reciprocal_tables::{ReciprocalTable, SpeciesTables, TableOptions},
    record::PawDataset,
};
use nalgebra::DMatrix;

fn kinetic_above(t: &ReciprocalTable, q0: f64) -> f64 {
    let (q, b) = (t.knots(), t.values());
    let mut s = 0.;
    for i in 1..q.len() {
        if q[i] <= q0 {
            continue;
        }
        let f = |k: usize| b[k] * b[k] * q[k].powi(4);
        s += 0.5 * (q[i] - q[i - 1]) * (f(i) + f(i - 1));
    }
    0.5 * s / (8. * std::f64::consts::PI.powi(3)) / t.norm()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let qs: Vec<f64> = [500.0, 900.0, 1400.0]
        .iter()
        .map(|ev: &f64| (2.0 * ev / 27.211_386_245_988_f64).sqrt())
        .collect();
    let (zetas, pols) = match std::env::var("SIZE").unwrap_or("DZP".into()).as_str() {
        "SZ" => (1, 0),
        "DZ" => (2, 0),
        "SZP" => (1, 1),
        _ => (2, 1),
    };
    let opts = TableOptions::default();
    for path in std::env::args().skip(1) {
        let ds = PawDataset::read(&ctx, std::path::Path::new(&path))?;
        if std::env::var("COND_ONLY").is_ok() {
            let mut worst = (0f64, 0usize);
            let mut peak = 0f64;
            let mut count = 0usize;
            for (l, c) in &ds.channels {
                let n = c.pseudo_waves.len();
                count = count.max(n);
                let b = DMatrix::from_row_slice(n, n, c.vanderbilt.data());
                let ev = ((&b + b.transpose()) * 0.5).symmetric_eigen().eigenvalues;
                let lo = ev.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min);
                let hi = ev.iter().map(|x| x.abs()).fold(0., f64::max);
                if hi / lo > worst.0 {
                    worst = (hi / lo, *l as usize);
                }
                for p in &c.projectors {
                    peak = peak.max(p.as_slice().iter().fold(0f64, |a, v| a.max(v.abs())));
                }
            }
            println!(
                "COND {path} max_cond={:.3e} at_l={} max_projector_peak={:.3e} max_projectors={}",
                worst.0, worst.1, peak, count
            );
            continue;
        }
        let sp = Species::from_dataset(&ctx, &ds, false, true)?;
        println!("FILE {path}");
        let recipe = Recipe::new(zetas, pols, None);
        let (shells, _report) = species(&ctx, &ds, &recipe)?;
        let w = |t: &ReciprocalTable, q: f64| t.weight_above(q).unwrap();
        // shells
        for s in &shells {
            let t = ReciprocalTable::transform(&ctx, s.l, &s.r, &s.values, &opts)?;
            let peak = s.values.iter().fold(0f64, |a, v| a.max(v.abs()));
            let last = s
                .values
                .iter()
                .rposition(|v| v.abs() > 1e-4 * peak)
                .unwrap_or(0);
            println!("  shell n={} l={} zeta={} pol={} r_last={:.3} norm={:.4} weight[500,900,1400]={:.2e} {:.2e} {:.2e} kinetic900={:.4}",
                s.n, s.l, s.zeta, s.polarization, s.r[last], t.norm(), w(&t, qs[0]), w(&t, qs[1]), w(&t, qs[2]), kinetic_above(&t, qs[1]));
        }
        // overlap per l
        for ch in &sp.channels {
            let l = ch.l;
            let sh: Vec<_> = shells.iter().filter(|s| s.l == l && !s.diffuse).collect();
            if sh.is_empty() {
                continue;
            }
            let m = sh.len();
            let mut gram = DMatrix::<f64>::zeros(m, m);
            let mut proj = DMatrix::<f64>::zeros(m, ch.projectors.len());
            for a in 0..m {
                for b in 0..m {
                    let f: Vec<f64> = (0..sh[a].r.len())
                        .map(|k| sh[a].values[k] * sh[b].values[k] * sh[a].r[k] * sh[a].r[k])
                        .collect();
                    gram[(a, b)] = simpson(&sh[a].r, &f)?;
                }
                for (i, p) in ch.projectors.iter().enumerate() {
                    // the projector on the shell's mesh, through its own spline
                    let f: Vec<f64> = (0..sh[a].r.len())
                        .map(|k| {
                            sh[a].values[k] * p.value_slope(sh[a].r[k]).0 * sh[a].r[k] * sh[a].r[k]
                        })
                        .collect();
                    proj[(a, i)] = simpson(&sh[a].r, &f)?;
                }
            }
            let s_paw = &gram + &proj * &ch.overlap * proj.transpose();
            let min = |x: &DMatrix<f64>| {
                let e = x.clone().symmetric_eigen().eigenvalues;
                (e.min(), e.max())
            };
            let (g0, g1) = min(&gram);
            let (s0, s1) = min(&s_paw);
            let (d0, d1) = min(&ch.overlap);
            let asym = |x: &DMatrix<f64>| (x - x.transpose()).amax();
            println!("  l={l}: asymmetry max|M-M^T| coupling {:.2e} overlap {:.2e} reference {:.2e} xc {:.2e} core_exchange {:.2e}; max|coupling| {:.3e}", asym(&ch.coupling), asym(&ch.overlap), asym(&ch.reference), asym(&ch.xc), asym(&ch.core_exchange), ch.coupling.amax());
            let ce = ch.coupling.clone().symmetric_eigen().eigenvalues;
            println!(
                "  l={l}: projectors {} coupling D eigenvalues min/max {:.3e} {:.3e} (Ha)",
                ch.projectors.len(),
                ce.min(),
                ce.max()
            );
            println!("  l={l}: radial Gram min/max {g0:.3e} {g1:.3e}; with PAW overlap min/max {s0:.3e} {s1:.3e}; dS min/max {d0:.3e} {d1:.3e}; shells {m}");
        }
        // conditioning of the projector set
        for (l, c) in &ds.channels {
            let n = c.pseudo_waves.len();
            let b = DMatrix::from_row_slice(n, n, c.vanderbilt.data());
            let ev = ((&b + b.transpose()) * 0.5).symmetric_eigen().eigenvalues;
            let (lo, hi) = (
                ev.iter().map(|x| x.abs()).fold(f64::INFINITY, f64::min),
                ev.iter().map(|x| x.abs()).fold(0., f64::max),
            );
            let peak: Vec<String> = c
                .projectors
                .iter()
                .map(|p| {
                    format!(
                        "{:.2e}",
                        p.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()))
                    )
                })
                .collect();
            let rpeak: Vec<String> = c
                .raw_projectors
                .iter()
                .map(|p| {
                    format!(
                        "{:.2e}",
                        p.as_slice().iter().fold(0f64, |a, v| a.max(v.abs()))
                    )
                })
                .collect();
            println!("  l={l}: B (vanderbilt) |eig| min {lo:.3e} max {hi:.3e} cond {:.2e}; projector peaks {} raw {}", hi / lo, peak.join(" "), rpeak.join(" "));
        }
        // fields
        let st = SpeciesTables::new(&ctx, &sp, 0.5, &opts)?;
        for p in &st.projectors {
            println!(
                "  projector l={} i={} weight[500,900,1400]={:.2e} {:.2e} {:.2e}",
                p.l,
                p.index,
                w(&p.table, qs[0]),
                w(&p.table, qs[1]),
                w(&p.table, qs[2])
            );
        }
        println!(
            "  v_sr local weight[500,900,1400]={:.2e} {:.2e} {:.2e} norm {:.3e}",
            w(&st.local, qs[0]),
            w(&st.local, qs[1]),
            w(&st.local, qs[2]),
            st.local.norm()
        );
        let r = ds.r.as_slice();
        let core =
            ReciprocalTable::transform(&ctx, 0, r, ds.smooth_core_density.as_slice(), &opts)?;
        println!("  smooth_core_density weight[500,900,1400]={:.2e} {:.2e} {:.2e} norm {:.3e} nlcc_radius {:?}", w(&core, qs[0]), w(&core, qs[1]), w(&core, qs[2]), core.norm(), ds.nlcc.r_nlcc);
        let vv = ReciprocalTable::transform(&ctx, 0, r, ds.valence_density.as_slice(), &opts)?;
        println!(
            "  valence_density weight[500,900,1400]={:.2e} {:.2e} {:.2e}",
            w(&vv, qs[0]),
            w(&vv, qs[1]),
            w(&vv, qs[2])
        );
        println!(
            "  radii: r_local={:.3} compensation={:.3} q_cut={} energy_offset={}",
            sp.local_radius, sp.compensation_radius, ds.q_cut, ds.energy_offset
        );
    }
    Ok(())
}
