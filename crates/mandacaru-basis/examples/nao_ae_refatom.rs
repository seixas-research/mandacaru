//! The free-atom LDA total energy of the radial (spherical, all-electron) atom solver on its
//! uniform grid. The energy converges as the square of the step (neon, 4000 / 8000 / 16000
//! points: -128.132 / -128.203 / -128.221 Ha), so at the default grid it is a reference of the
//! orbital shapes, not of the total energy.
//! usage: nao_ae_refatom Z [scalar|none] [POINTS] [uniform|converged] [FUNCTIONAL]
//! `FUNCTIONAL` (default `lda`) is `lda`, `pbe` or `r2scan`; `uniform` selects the uniform-grid
//! solver (`atom::solve_functional`), anything else the converged mapped-grid one.
use mandacaru_models::{
    atom::{self, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let z: u8 = a[1].parse().expect("Z");
    let scalar = a.get(2).is_some_and(|s| s == "scalar");
    let functional = a.get(5).cloned().unwrap_or_else(|| "lda".to_string());
    let ctx = mandacaru_math::Context::new(Some(2), 3 << 30).unwrap();
    let points = a.get(3).map_or_else(
        || 4000usize.max((z as f64 * 25. / 0.2).ceil() as usize),
        |v| v.parse().unwrap(),
    );
    let options = AtomOptions {
        points,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let atom = if scalar {
        let model = atom::AtomModel {
            functional: functional.clone(),
            relativity: Treatment::Scalar,
            j_shares: JShares::LowerFirst,
        };
        atom::solve_model_converged(&ctx, z, &options, &model, None, None).unwrap()
    } else {
        match a.get(4).map(String::as_str) {
            Some("uniform") => {
                atom::solve_functional(&ctx, z, &options, None, None, &functional).unwrap()
            }
            _ => atom::solve_converged(&ctx, z, &options, &functional, None, None).unwrap(),
        }
    };
    println!(
        "Z={z} radial {functional} total energy {:.6} Ha converged={} iterations={} lowest level {:.6} Ha",
        atom.energy, atom.converged, atom.iterations, atom.eigenvalues[0]
    );
}
