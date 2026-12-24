//! The free-atom LDA total energies of the radial atom solver against the NIST atomic reference
//! data (Kotochigova, Levine, Shirley, Johnson, Phys. Rev. A 55, 191 (1997), the "LDA" column:
//! non-spin-polarized, nonrelativistic, point nucleus, Vosko-Wilk-Nusair correlation).
//!
//! The solver's LDA is Perdew-Zunger. The total energy of the Vosko-Wilk-Nusair functional is
//! the solver's plus `int 4 pi r^2 n (e_c^VWN - e_c^PZ) dr` on the converged density (first
//! order in the functional difference; the density response is second order, microhartree).
//!
//! usage: nao_ae_nist FILE [POINTS]
//! FILE has one atom per line: `Z SYMBOL E_NIST_LDA E_NIST_LSD CONFIGURATION` with the
//! configuration as `1s2 2s2 2p6 ...` (empty: the solver's own ground configuration).
use mandacaru_models::{
    atom::{self, AtomOptions},
    spherical,
};
use std::f64::consts::PI;

fn vwn_paramagnetic(rs: f64) -> f64 {
    let (a, x0, b, c) = (0.0310907, -0.10498, 3.72744, 12.9352);
    let x = rs.sqrt();
    let cap_x = x * x + b * x + c;
    let cap_x0 = x0 * x0 + b * x0 + c;
    let q = (4. * c - b * b).sqrt();
    let atan = (q / (2. * x + b)).atan();
    let dx = x - x0;
    a * ((x * x / cap_x).ln() + 2. * b / q * atan
        - b * x0 / cap_x0 * ((dx * dx / cap_x).ln() + 2. * (b + 2. * x0) / q * atan))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1]).expect("data file");
    let ctx = mandacaru_math::Context::new(Some(2), 3 << 30).unwrap();
    println!("   Z   sym        E_solver (PZ)      E (VWN)        NIST LDA     VWN-NIST (mHa)");
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let z: u8 = f[0].parse().unwrap();
        let nist: f64 = f[2].parse().unwrap();
        let mut config = Vec::new();
        for token in &f[4..] {
            let n: usize = token[0..1].parse().unwrap();
            let l = "spdf".find(&token[1..2]).unwrap();
            let q: f64 = token[2..].parse().unwrap();
            config.push((n, l, q));
        }
        if config.is_empty() {
            config.push((1, 0, 1.));
        }
        let points = a.get(2).map_or_else(
            || 4000usize.max((z as f64 * 25. / 0.2).ceil() as usize),
            |v| v.parse().unwrap(),
        );
        let options = AtomOptions {
            points,
            r_max: 25.,
            max_iterations: 300,
            tolerance: 1e-8,
            mixing: 0.3,
        };
        let atom = atom::solve_converged(&ctx, z, &options, "lda", Some(&config), None).unwrap();
        let r = atom.r.as_slice();
        let rho: Vec<f64> = atom.density.as_slice().iter().map(|d| d.max(0.)).collect();
        let rho = rho.as_slice();
        let n = r.len();
        let h = r[0];
        let xc = spherical::exchange_correlation(&ctx, r, rho, "lda", false).unwrap();
        let mut delta = 0.;
        for i in 0..n {
            let d = rho[i].max(1e-300);
            let rs = (3. / (4. * PI * d)).cbrt();
            let ex = -0.75 * (3. / PI).cbrt() * d.cbrt();
            let ec_pz = xc.per_particle.as_slice()[i] - ex;
            let w = if i == n - 1 { 0.5 } else { 1. };
            delta += w * h * 4. * PI * r[i] * r[i] * d * (vwn_paramagnetic(rs) - ec_pz);
        }
        let total = atom.energy + delta;
        println!(
            "{z:4} {:>5} {:18.6} {:14.6} {:14.6} {:10.3}{}",
            f[1],
            atom.energy,
            total,
            nist,
            (total - nist) * 1e3,
            if atom.converged {
                ""
            } else {
                "  NOT CONVERGED"
            }
        );
    }
}
