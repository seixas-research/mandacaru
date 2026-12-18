//! TEMPORARY (deleted after use): the phase-error curve of every spin-orbit branch (and scalar channel) of a Dirac PAW file around its occupied references.
//! `branch_curve FILE`
use mandacaru_math::Context;
use mandacaru_paw::{
    diagnose::{
        kappa,
        reference::{reference_atom, AeLogs, AllElectron},
        scattering::phase_curve,
        view::Smooth,
    },
    record::PawDataset,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(2), 6usize << 30)?;
    let path = std::env::args().nth(1).expect("file");
    let radii: Vec<Option<f64>> = std::env::args().skip(2).map(|a| a.parse().ok()).collect();
    let radii = if radii.is_empty() { vec![None] } else { radii };
    let ds = PawDataset::read(&ctx, std::path::Path::new(&path))?;
    let atom = reference_atom(&ctx, &ds)?;
    let scalar = Smooth::scalar(&ctx, &ds)?;
    let ae = AllElectron::new(
        &atom,
        scalar.atomic_number,
        &scalar.frozen,
        &scalar.semicore,
    );
    let branches = kappa::branches(&ctx, &ds)?;
    let mut cache = AeLogs::new();
    for (name, smooth) in [("scalar", &scalar), ("branch", &branches)] {
        for (key, channel) in &smooth.channels {
            if key.l != 1 {
                continue;
            }
            println!(
                "{name} l={} kappa={:?} r_cut={:.3} proj_radius={:.3} energies={:?} occupations={:?}",
                key.l, key.kappa, channel.r_cut, channel.projector_radius(smooth.r_cut_local),
                channel.energies, channel.occupations
            );
            let center = channel.energies[0];
            for r_match in &radii {
                let curve = phase_curve(
                    &ctx, smooth, &ae, &mut cache, *key, channel, center, 1.0, *r_match,
                )
                .map_err(|e| format!("{e:?}"))?;
                let text: Vec<String> = curve
                    .iter()
                    .map(|(e, p)| format!("{:+.2}:{:.3}", e - center, p))
                    .collect();
                println!("  r_match={r_match:?} curve {}", text.join(" "));
            }
        }
    }
    Ok(())
}
