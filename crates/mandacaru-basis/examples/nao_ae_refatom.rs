//! The free-atom LDA total energy of the radial (spherical, all-electron) atom solver, the
//! converged-basis reference of the `NAO-AE` total energies.
//! usage: nao_ae_refatom Z [scalar]
use mandacaru_models::{
    atom::{self, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let z: u8 = a[1].parse().expect("Z");
    let scalar = a.get(2).is_some_and(|s| s == "scalar");
    let ctx = mandacaru_math::Context::new(Some(2), 3 << 30).unwrap();
    let points = 4000usize.max((z as f64 * 25. / 0.2).ceil() as usize);
    let options = AtomOptions {
        points,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let atom = if scalar {
        let model = atom::AtomModel {
            functional: "lda".to_string(),
            relativity: Treatment::Scalar,
            j_shares: JShares::LowerFirst,
        };
        atom::solve_model(&ctx, z, &options, &model, None, None).unwrap()
    } else {
        atom::solve(&ctx, z, &options, None, None).unwrap()
    };
    println!(
        "Z={z} radial LDA total energy {:.6} Ha converged={} iterations={}",
        atom.energy, atom.converged, atom.iterations
    );
}
