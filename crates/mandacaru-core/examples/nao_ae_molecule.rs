//! The relaxed geometry of a small closed-shell NAO-AE molecule (water, ammonia or methane) from
//! the analytic force of the Rust molecular engine (quasi-Newton on the Cartesian coordinates, no
//! Python): the bond length and the bond angle at the end.
//! `nao_ae_molecule h2o|nh3|ch4 ZETA,POLARIZATION LEVEL XC ONSET_ANGSTROM VALENCE_TAIL`
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const BOX_HALF: f64 = 12.0;

/// Start geometry (Bohr, about the origin): numbers, positions, bond length (Angstrom) and angle.
fn start(name: &str) -> (Vec<u8>, Vec<[f64; 3]>, usize) {
    let bohr = LengthUnit::Angstrom.to_bohr(1.0);
    match name {
        "h2o" => {
            let (r, half) = (0.975 * bohr, 52.0f64.to_radians());
            (
                vec![8, 1, 1],
                vec![
                    [0., 0., 0.],
                    [r * half.sin(), 0., r * half.cos()],
                    [-r * half.sin(), 0., r * half.cos()],
                ],
                5,
            )
        }
        "nh3" => {
            let r = 1.03 * bohr;
            let cos_alpha = 104.8f64.to_radians().cos();
            let cos_theta = ((2. * cos_alpha + 1.) / 3.).sqrt();
            let sin_theta = (1. - cos_theta * cos_theta).sqrt();
            let mut positions = vec![[0., 0., 0.]];
            for k in 0..3 {
                let phi = 2. * std::f64::consts::PI * k as f64 / 3.;
                positions.push([
                    r * sin_theta * phi.cos(),
                    r * sin_theta * phi.sin(),
                    -r * cos_theta,
                ]);
            }
            (vec![7, 1, 1, 1], positions, 5)
        }
        "ch4" => {
            let d = 1.10 * bohr / 3f64.sqrt();
            (
                vec![6, 1, 1, 1, 1],
                vec![
                    [0., 0., 0.],
                    [d, d, d],
                    [d, -d, -d],
                    [-d, d, -d],
                    [-d, -d, d],
                ],
                5,
            )
        }
        _ => panic!("h2o, nh3 or ch4"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let name = a[1].as_str();
    let (n_zeta, n_pol) = {
        let mut it = a[2].split(',');
        (
            it.next().unwrap().parse::<u8>()?,
            it.next().unwrap().parse::<u8>()?,
        )
    };
    let level = a[3].parse::<u8>()?;
    let xc = a[4].as_str();
    let onset: f64 = a[5].parse()?;
    let tail = a[6].as_str();
    let ctx = Context::new(Some(3), 4usize << 30)?;
    let (on, width, end) = mandacaru_basis::nao_ae::wall_radii(onset, 1.0);
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{n_zeta},"n_polarization":{n_pol},"onset":{on},"width":{width},"wall_radius":{end},"scale":1.0,"points":4000,"r_max":25.0,"linear_dependence_tol":0.0001,"tail_norm":0.0001,"integration_level":{level},"relativity":"none","extra":null,"valence_tail":{tail},"reference_functional":"{}"}}"#,
        if xc == "lda" { "lda" } else { "pbe" }
    );
    let (numbers, positions, pairs) = start(name);
    let n = numbers.len();
    let mut x: Vec<f64> = positions
        .iter()
        .flat_map(|p| p.iter().map(|v| v + BOX_HALF))
        .collect();
    let evaluate = |x: &[f64]| -> Result<(f64, Vec<f64>), Box<dyn std::error::Error>> {
        let positions = x.chunks(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>();
        let geometry = Geometry::new(
            numbers.clone(),
            positions,
            [
                [2. * BOX_HALF, 0., 0.],
                [0., 2. * BOX_HALF, 0.],
                [0., 0., 2. * BOX_HALF],
            ],
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false)?;
        let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None)?;
        let options = ScfOptions {
            tolerance: 1e-8,
            ..Default::default()
        };
        let state = integrals.kohn_sham(xc, [pairs, pairs], false, &options)?;
        assert!(state.converged);
        let gradient = integrals.gradient(&state)?;
        Ok((
            state.electronic_energy + integrals.nuclear,
            gradient.total.as_slice().to_vec(),
        ))
    };
    // BFGS with an inverse Hessian starting at 2 Bohr^2/Ha, steps capped at 0.15 Bohr.
    let dim = 3 * n;
    let mut inverse = vec![0.; dim * dim];
    for i in 0..dim {
        inverse[i * dim + i] = 2.;
    }
    let (mut energy, mut g) = evaluate(&x)?;
    for step in 0..30 {
        let gmax = g.iter().fold(0f64, |m, v| m.max(v.abs()));
        println!("step {step}: E={energy:.6} max|g|={gmax:.2e}");
        if gmax < 2e-4 {
            break;
        }
        let mut s: Vec<f64> = (0..dim)
            .map(|i| -(0..dim).map(|j| inverse[i * dim + j] * g[j]).sum::<f64>())
            .collect();
        let largest = s.iter().fold(0f64, |m, v| m.max(v.abs()));
        if largest > 0.15 {
            s.iter_mut().for_each(|v| *v *= 0.15 / largest);
        }
        let next: Vec<f64> = x.iter().zip(&s).map(|(a, b)| a + b).collect();
        let (e_next, g_next) = evaluate(&next)?;
        let y: Vec<f64> = g_next.iter().zip(&g).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > 1e-12 {
            let hy: Vec<f64> = (0..dim)
                .map(|i| (0..dim).map(|j| inverse[i * dim + j] * y[j]).sum())
                .collect();
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for i in 0..dim {
                for j in 0..dim {
                    inverse[i * dim + j] +=
                        (1. + yhy / sy) * s[i] * s[j] / sy - (hy[i] * s[j] + s[i] * hy[j]) / sy;
                }
            }
        }
        x = next;
        energy = e_next;
        g = g_next;
    }
    let bohr = LengthUnit::Angstrom.to_bohr(1.0);
    let at = |i: usize| [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
    let distance = |i: usize, j: usize| {
        let (p, q) = (at(i), at(j));
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt() / bohr
    };
    let angle = |i: usize, j: usize, k: usize| {
        let (p, q, r) = (at(i), at(j), at(k));
        let u = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let v = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
        let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let norms =
            (u.iter().map(|c| c * c).sum::<f64>() * v.iter().map(|c| c * c).sum::<f64>()).sqrt();
        (dot / norms).acos().to_degrees()
    };
    let gmax = g.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tail_text = if n >= 3 {
        format!(", angle {:.1} deg", angle(0, 1, 2))
    } else {
        String::new()
    };
    println!(
        "{name} size={n_zeta},{n_pol} level={level} {xc} onset={onset}: bond {:.4} A{tail_text}, E={energy:.6} Ha, max|g|={gmax:.1e}",
        distance(0, 1)
    );
    Ok(())
}
