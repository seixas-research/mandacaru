//! The shift the confinement (onset, width in Angstrom) gives to the valence levels of the
//! free atom: `nao_ae_confine Z ONSET_ANGSTROM [VALENCE_TAIL]`.
use mandacaru_math::Context;
use mandacaru_models::atom::{self, AtomOptions};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let z: u8 = a[1].parse().expect("Z");
    let onset: f64 = a[2].parse().expect("onset");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let (on, wid, end) = mandacaru_basis::nao_ae::wall_radii(onset, 1.0);
    let spec = serde_json::json!({
        "name": "NAO-AE", "n_zeta": 1, "n_polarization": 0, "onset": on, "width": wid, "wall_radius": end,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null,
        "valence_tail": a.get(3).map(|v| v.parse::<f64>().unwrap())
    });
    let tables = mandacaru_basis::nao_ae::build(&ctx, z, &spec).unwrap();
    let points = 4000usize.max((z as f64 * 25. / 0.2).ceil() as usize);
    let options = AtomOptions {
        points,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let free = atom::solve(&ctx, z, &options, None, None).unwrap();
    let outer = free.occupations.iter().map(|s| s.0).max().unwrap();
    let mut worst = 0f64;
    let mut text = String::new();
    for (i, &(n, l, _)) in free.occupations.iter().enumerate() {
        let shift = tables[i].1.energy - free.eigenvalues[i];
        if n == outer || (l == 2 && n + 1 == outer) {
            worst = worst.max(shift);
            text += &format!(" {n}{l}:{:.2e}", shift);
        }
    }
    println!("Z={z} onset={onset} max valence shift {worst:.3e} Ha{text}");
}
