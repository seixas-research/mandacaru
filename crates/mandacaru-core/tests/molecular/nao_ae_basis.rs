//! The default `NAO-AE` basis builds for every element up to krypton, with and without the
//! scalar-relativistic reference atom.
use mandacaru_math::Context;

fn spec(tier: u8, relativity: &str) -> serde_json::Value {
    serde_json::json!({
        "name": "NAO-AE", "tier": tier, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": relativity, "extra": null
    })
}

fn tables(
    ctx: &Context,
    z: u8,
    tier: u8,
    relativity: &str,
) -> Vec<(usize, std::sync::Arc<mandacaru_basis::radial::Table>)> {
    mandacaru_basis::nao_ae::build(ctx, z, &spec(tier, relativity)).unwrap()
}

#[test]
fn the_scalar_shells_of_carbon_and_silicon_match_the_plain_shells() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for z in [6u8, 14] {
        let plain = tables(&ctx, z, 1, "none");
        let scalar = tables(&ctx, z, 1, "scalar");
        assert_eq!(plain.len(), scalar.len());
        for ((l0, a), (l1, b)) in plain.iter().zip(&scalar) {
            assert_eq!(l0, l1);
            // The relativistic shift of a light atom's shell is far below the confinement's.
            assert!(
                (a.energy - b.energy).abs() < 0.05 * a.energy.abs().max(1.),
                "{z}: {} {}",
                a.energy,
                b.energy
            );
        }
    }
}

#[test]
fn the_default_scalar_basis_builds_for_the_3d_series_and_a_heavy_element() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for z in [21u8, 24, 26, 29, 30] {
        let built = tables(&ctx, z, 1, "scalar");
        assert!(built.len() > 8, "{z}");
        // The 1s shell of the confined scalar atom is the unconfined one: about -z^2/2 Ha.
        let lowest = built
            .iter()
            .map(|(_, t)| t.energy)
            .fold(f64::INFINITY, f64::min);
        assert!(
            lowest < -0.3 * (z as f64).powi(2) && lowest > -0.5 * (z as f64).powi(2),
            "{z}: {lowest}"
        );
    }
    // The cap holds for a large Z (1s near -3000 Ha for gold).
    let gold = tables(&ctx, 79, 0, "scalar");
    let lowest = gold
        .iter()
        .map(|(_, t)| t.energy)
        .fold(f64::INFINITY, f64::min);
    assert!(lowest < -2000. && lowest > -4000., "{lowest}");
}

fn lowest_s(built: &[(usize, std::sync::Arc<mandacaru_basis::radial::Table>)]) -> f64 {
    built
        .iter()
        .filter(|(l, _)| *l == 0)
        .map(|(_, t)| t.energy)
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn the_scalar_relativistic_1s_lies_below_the_plain_one_and_matches_the_free_atom() {
    use mandacaru_models::{
        atom::{solve_model, AtomModel, AtomOptions},
        configuration::JShares,
        relativity::Treatment,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for (z, tolerance) in [(6u8, 1e-3), (14, 1e-2), (29, 0.3)] {
        let plain = lowest_s(&tables(&ctx, z, 0, "none"));
        let scalar = lowest_s(&tables(&ctx, z, 0, "scalar"));
        assert!(scalar < plain, "{z}: scalar {scalar} plain {plain}");
        // The free scalar-relativistic atom: the confinement moves a 1s shell by less than the
        // tolerance.
        let points = 4000usize.max((z as f64 * 25. / 0.2).ceil() as usize);
        let options = AtomOptions {
            points,
            r_max: 25.,
            max_iterations: 200,
            tolerance: 1e-6,
            mixing: 0.3,
        };
        let free = |treatment| {
            let model = AtomModel {
                functional: "lda".to_string(),
                relativity: treatment,
                j_shares: JShares::LowerFirst,
            };
            solve_model(&ctx, z, &options, &model, None, None)
                .unwrap()
                .eigenvalues[0]
        };
        let (free_plain, free_scalar) = (free(Treatment::None), free(Treatment::Scalar));
        println!(
            "{z}: plain {plain} scalar {scalar} free plain {free_plain} free scalar {free_scalar}"
        );
        assert!(free_scalar < free_plain);
        // The confinement moves a 1s shell by the same amount with and without the relativistic
        // terms: the shift between the scalar and plain shells is the free atoms' (to a few
        // percent of it).
        let (shell, atom) = (scalar - plain, free_scalar - free_plain);
        assert!(
            (shell - atom).abs() < tolerance,
            "{z}: shell shift {shell} atom shift {atom}"
        );
    }
}
