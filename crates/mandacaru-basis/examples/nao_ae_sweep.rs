//! Coverage of the default `NAO-AE` basis: one element per process.
//! usage: nao_ae_sweep Z   (prints one line per relativity option and size; `NAO_AE_PLAIN_ONLY` or
//! `NAO_AE_SCALAR_ONLY` keeps one relativity)
use mandacaru_math::Context;

/// `(n_zeta, n_polarization)` of SZ, SZP, DZ, DZP, DZ2P, TZ, TZP, TZ2P, QZ, QZP and QZ2P.
const SIZES: [(u8, u8); 11] = [
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (4, 0),
    (4, 1),
    (4, 2),
];

fn main() {
    let z: u8 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("Z");
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let relativities: Vec<&str> = if std::env::var("NAO_AE_PLAIN_ONLY").is_ok() {
        vec!["none"]
    } else if std::env::var("NAO_AE_SCALAR_ONLY").is_ok() {
        vec!["scalar"]
    } else {
        vec!["none", "scalar"]
    };
    for relativity in relativities {
        for (n_zeta, n_polarization) in SIZES {
            let spec = serde_json::json!({
                "name": "NAO-AE", "n_zeta": n_zeta, "n_polarization": n_polarization, "onset": 5.669, "width": 1.889,
                "wall_radius": 7.558, "scale": 1.0, "points": 4000, "r_max": 25.0,
                "linear_dependence_tol": 1e-4, "tail_norm": 1e-4, "integration_level": 1,
                "relativity": relativity, "extra": null
            });
            let t0 = std::time::Instant::now();
            match mandacaru_basis::nao_ae::build(&ctx, z, &spec) {
                Ok(t) => {
                    let mut count = [0usize; 5];
                    for (l, _) in t.iter() {
                        count[(*l).min(4)] += 1;
                    }
                    let low = t
                        .iter()
                        .map(|(_, x)| x.energy)
                        .fold(f64::INFINITY, f64::min);
                    // FNV-1a digest of every tabulated value and energy: equal digests are
                    // bit-identical bases.
                    let mut digest = 0xcbf29ce484222325u64;
                    for (l, x) in t.iter() {
                        for v in x.values.as_slice().iter().chain([x.energy].iter()) {
                            for byte in v.to_bits().to_le_bytes().into_iter().chain([*l as u8]) {
                                digest = (digest ^ byte as u64).wrapping_mul(0x100000001b3);
                            }
                        }
                    }
                    println!(
                        "Z={z} {relativity} size={n_zeta},{n_polarization} OK n={} spdfg={count:?} e1s={low:.4} digest={digest:016x} t={:.1}s",
                        t.len(),
                        t0.elapsed().as_secs_f64()
                    );
                }
                Err(e) => println!(
                    "Z={z} {relativity} size={n_zeta},{n_polarization} FAIL {}",
                    format!("{e}").replace('\n', " ")
                ),
            }
        }
    }
}
