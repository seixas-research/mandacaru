//! TEMPORARY (deleted after use): one PAW-LCAO atom through the molecular engine, from a library file.
//! `atom_probe FILE.parquet Z ALPHA BETA SIZE SPACING_ANGSTROM [drop=l:index,...]`
//! `drop` removes a projector (partial wave) of a channel from the species handed to the engine.
#[path = "../tests/common/paw_molecular_support/mod.rs"]
mod paw_molecular_support;
use mandacaru_math::Context;
use mandacaru_molecular::{paw::Arrays, ScfOptions};
use mandacaru_paw::{
    basis_recipe::{species, Recipe},
    record::PawDataset,
};
use paw_molecular_support::{dataset, molecule_with, Shell};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ctx = Context::new(Some(2), 4usize << 30)?;
    let ds = if let Some(spec) = a[1].strip_prefix("gen:") {
        // gen:SYMBOL:XC[:anchor=E][:third=E][:offset=E][:q_cut=Q][:unitary]
        let f: Vec<&str> = spec.split(':').collect();
        let mut o = mandacaru_paw::generate::request::Overrides::default();
        for kv in &f[2..] {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            match k {
                "anchor" => o.extra_anchor = Some(v.parse()?),
                "third" => o.third_reference = Some(v.parse()?),
                "offset" => o.energy_offset = Some(v.parse()?),
                "q_cut" => o.q_cut = Some(v.parse()?),
                "deficit" => o.norm_deficit = Some(Some(v.parse()?)),
                "valence" => o.third_valence_only = Some(true),
                "rebasis" => o.rebasis = Some(v.parse()?),
                "nbessel" => o.n_bessel = Some(v.parse()?),
                "unitary" => o.norm_deficit = Some(Some(0.0)),
                other => return Err(format!("unknown {other}").into()),
            }
        }
        let (recipe, _) = mandacaru_paw::generate::request::resolve(
            f[0],
            mandacaru_paw::record::Family::PawLcao,
            f[1],
            "scalar",
            o,
        )?;
        let atom = mandacaru_paw::generate::reference::solve_reference(&ctx, &recipe)?;
        let g = mandacaru_paw::generate::generate_with_atom(&ctx, &recipe, &atom)?;
        let t = mandacaru_paw::diagnose::quality::partial_wave_tails(&ctx, &g.dataset)?;
        println!(
            "generated {}: projectors per l {:?}, worst tail {:.4}",
            f[0],
            g.dataset
                .channels
                .iter()
                .map(|(l, c)| (*l, c.projectors.len()))
                .collect::<Vec<_>>(),
            t.values().copied().fold(0., f64::max)
        );
        g.dataset
    } else {
        PawDataset::read(&ctx, std::path::Path::new(&a[1]))?
    };
    let z: u8 = a[2].parse()?;
    let (na, nb): (usize, usize) = (a[3].parse()?, a[4].parse()?);
    let (zetas, pols) = match a[5].as_str() {
        "SZ" => (1, 0),
        "DZ" => (2, 0),
        "SZP" => (1, 1),
        _ => (2, 1),
    };
    let h: f64 = a[6].parse::<f64>()? / 0.529_177_210_903;
    let cutoff = if std::env::var("NOFILTER").is_ok() {
        None
    } else {
        Some(mandacaru_math::derived::nyquist_wavevector(
            mandacaru_basis::filter::NYQUIST_FRACTION,
            h,
        )?)
    };
    let (shells, _) = species(&ctx, &ds, &Recipe::new(zetas, pols, cutoff))?;
    let tuples: Vec<Shell> = shells
        .iter()
        .map(|s| (s.l, s.r.clone(), s.values.clone()))
        .collect();
    let mut arrays = Arrays::new();
    let sp = dataset::record_species(&ctx, &mut arrays, &ds, "s0.");
    let cell = 16.0;
    let c = cell / 2.;
    let m = molecule_with(
        &ctx,
        &[z],
        &[[c, c, c]],
        cell,
        h,
        (vec![sp], vec![0], arrays),
        "raw",
        &tuples,
        &[],
    );
    println!(
        "m = {} basis functions, smallest overlap eigenvalue {:.4e}, max |Lowdin| {:.3e}",
        m.m(),
        m.overlap_min,
        m.lowdin.amax()
    );
    {
        let n = m.m();
        let one = nalgebra::DMatrix::from_row_slice(n, n, m.one.as_slice());
        let asym = (&one - one.transpose()).amax();
        let ev = ((&one + one.transpose()) * 0.5)
            .symmetric_eigen()
            .eigenvalues;
        println!(
            "core Hamiltonian: max|H-H^T| {:.3e}, max|H| {:.3e}, eigenvalues min {:.4} max {:.4}",
            asym,
            one.amax(),
            ev.min(),
            ev.max()
        );
        if let Some(c) = &m.corrections {
            println!("PAW corrections: overlap asym {:.3e}, max {:.3e}; potential asym {:.3e}, max {:.3e}", (&c.overlap - c.overlap.transpose()).amax(), c.overlap.amax(), (&c.potential - c.potential.transpose()).amax(), c.potential.amax());
        }
    }
    let o = ScfOptions {
        tolerance: 1e-9,
        max_iterations: 100,
        ..Default::default()
    };
    match m.kohn_sham("pbe", [na, nb], na != nb, &o) {
        Ok(s) => println!(
            "OK converged={} iterations={} E={:.8} Ha",
            s.converged,
            s.iterations.len(),
            s.electronic_energy
        ),
        Err(e) => println!("ERR {e}"),
    }
    Ok(())
}
