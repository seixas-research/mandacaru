//! `nao_ae_radii Z TIER`: the mean radius of every function of the default basis.
use mandacaru_math::Context;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let z: u8 = a[1].parse().unwrap();
    let tier: u8 = a[2].parse().unwrap();
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let spec = serde_json::json!({
        "name": "NAO-AE", "tier": tier, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null
    });
    for (l, t) in mandacaru_basis::nao_ae::build(&ctx, z, &spec).unwrap() {
        let (mut num, mut den) = (0., 0.);
        for (k, v) in t.values.as_slice().iter().enumerate().skip(1) {
            let r = k as f64 * t.step;
            num += v * v * r.powi(3);
            den += v * v * r * r;
        }
        println!("l={l} energy={:.4} <r>={:.3}", t.energy, num / den);
    }
}
