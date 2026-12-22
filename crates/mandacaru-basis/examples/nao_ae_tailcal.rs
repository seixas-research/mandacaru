//! TEMPORARY calibration: radius (Bohr) beyond which the outermost free-atom shell holds
//! 1e-1, 1e-2, 1e-3 of its charge: `nao_ae_tailcal Z`.
use mandacaru_math::Context;
use mandacaru_models::atom::{self, AtomOptions};

fn main() {
    let z: u8 = std::env::args().nth(1).unwrap().parse().unwrap();
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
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
    let r = free.r.as_slice();
    let h = r[1] - r[0];
    let mut line = format!("Z={z}");
    for (i, &(n, l, _)) in free.occupations.iter().enumerate() {
        if n != outer {
            continue;
        }
        let u = free.orbitals[i].as_slice();
        let total: f64 = u.iter().map(|v| v * v).sum::<f64>() * h;
        let mut acc = 0.;
        let mut out = [0f64; 3];
        let mut k = 0;
        let marks = [0.1, 0.01, 0.001];
        for (j, v) in u.iter().enumerate() {
            acc += v * v * h;
            let t = 1. - acc / total;
            while k < 3 && t < marks[k] {
                out[k] = r[j];
                k += 1;
            }
        }
        line += &format!(" {n}{l}: {:.2} {:.2} {:.2}", out[0], out[1], out[2]);
    }
    println!("{line}");
}
