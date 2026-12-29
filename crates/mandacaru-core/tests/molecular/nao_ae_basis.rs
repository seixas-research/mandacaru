//! The default `NAO-AE` basis builds for every element up to krypton, with and without the
//! scalar-relativistic reference atom.
use mandacaru_math::Context;

fn spec(size: u8, relativity: &str) -> serde_json::Value {
    serde_json::json!({
        "name": "NAO-AE", "n_zeta": size + 1, "n_polarization": size, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": relativity, "extra": null
    })
}

fn tables(
    ctx: &Context,
    z: u8,
    size: u8,
    relativity: &str,
) -> Vec<(usize, std::sync::Arc<mandacaru_basis::radial::Table>)> {
    mandacaru_basis::nao_ae::build(ctx, z, &spec(size, relativity)).unwrap()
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
    for z in [21u8, 26, 30] {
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
fn the_scalar_relativistic_atom_shifts_carbon_and_silicon_as_the_reference_tables_do() {
    use mandacaru_models::{
        atom::{solve_converged, solve_model_converged, AtomModel, AtomOptions},
        configuration::JShares,
        relativity::Treatment,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // Shifts (scalar-relativistic minus plain, Ha) of the 1s level and of the total energy of the
    // local-density atom, from the downloaded NIST atomic reference tables (LDA and ScRLDA
    // columns): carbon -9.946149 - -9.947718 and -37.434170 - -37.425749, silicon
    // -65.262441 - -65.184426 and -288.696551 - -288.198397. The 1s of carbon lies ABOVE the plain
    // one (the relativistic exchange and the contraction of the valence shell outweigh the
    // mass-velocity lowering of the 1s); silicon's lies below.
    let reference = [(6u8, 0.001569, -0.008421), (14, -0.078015, -0.498154)];
    for (z, shift_1s, shift_total) in reference {
        let options = AtomOptions {
            points: 16000,
            r_max: 25.,
            max_iterations: 200,
            tolerance: 1e-8,
            mixing: 0.3,
        };
        let plain = solve_converged(&ctx, z, &options, "lda", None, None).unwrap();
        let model = AtomModel {
            functional: "lda".to_string(),
            relativity: Treatment::Scalar,
            j_shares: JShares::LowerFirst,
        };
        let scalar = solve_model_converged(&ctx, z, &options, &model, None, None).unwrap();
        let (d1s, dtotal) = (
            scalar.eigenvalues[0] - plain.eigenvalues[0],
            scalar.energy - plain.energy,
        );
        println!(
            "{z}: 1s shift {d1s} (table {shift_1s}) total shift {dtotal} (table {shift_total})"
        );
        assert!((d1s - shift_1s).abs() < 3e-4, "{z}: 1s shift {d1s}");
        assert!(
            (dtotal - shift_total).abs() < 6e-4,
            "{z}: total shift {dtotal}"
        );
        // The scalar basis shell is the atom's own 1s, which the wall of the default basis does
        // not move.
        let shell = lowest_s(&tables(&ctx, z, 0, "scalar"));
        assert!(
            (shell - scalar.eigenvalues[0]).abs() < 2e-3 * scalar.eigenvalues[0].abs().max(1.),
            "{z}: shell {shell} free atom {}",
            scalar.eigenvalues[0]
        );
    }
}

#[test]
fn the_scalar_relativistic_gradient_atom_converges_on_the_mapped_grid_with_the_local_density_shift()
{
    use mandacaru_models::{
        atom::{solve_converged, solve_model_converged, AtomModel, AtomOptions},
        configuration::JShares,
        relativity::Treatment,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = AtomOptions {
        points: 4000,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    // The relativistic shift of the total energy is a property of the core, which the gradient
    // correction hardly touches: the PBE shift of carbon is within 1 mHa of the local-density
    // one (measured -8.6 and -9.0 mHa; the NIST tables give -8.4 mHa for the local-density one).
    let z = 6u8;
    let shift = |functional: &str| {
        let model = AtomModel {
            functional: functional.to_string(),
            relativity: Treatment::Scalar,
            j_shares: JShares::LowerFirst,
        };
        let scalar = solve_model_converged(&ctx, z, &options, &model, None, None).unwrap();
        assert!(
            scalar.converged,
            "{functional} scalar atom did not converge"
        );
        let plain = solve_converged(&ctx, z, &options, functional, None, None).unwrap();
        scalar.energy - plain.energy
    };
    let (lda, pbe) = (shift("lda"), shift("pbe"));
    println!("{z}: scalar shift of the total energy lda {lda} pbe {pbe}");
    assert!(lda < -0.006 && lda > -0.012, "{lda}");
    assert!((pbe - lda).abs() < 1e-3, "lda {lda} pbe {pbe}");
}

#[test]
fn every_radial_function_arrives_at_its_wall_with_no_value_and_no_slope() {
    // A slope left at the wall steps the integrals as a grid point crosses it, so the energy of a
    // geometry jumps and its force is no longer its derivative.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for wall in [2.5, 2.51, 3.5, 6.] {
        let spec = serde_json::json!({
            "name": "NAO-AE", "n_zeta": 2, "n_polarization": 1, "onset": wall * 2. / 3.,
            "width": wall / 3., "wall_radius": wall, "scale": 1.0, "points": 600, "r_max": 20.0,
            "linear_dependence_tol": 1e-4, "tail_norm": null, "integration_level": 0
        });
        for (l, table) in mandacaru_basis::nao_ae::build(&ctx, 1, &spec).unwrap() {
            let (value, slope) = table.value_slope(table.radius() - 1e-9);
            assert!(
                value.abs() < 1e-12 && slope.abs() < 1e-8,
                "wall {wall} l {l}: value {value:e}, slope {slope:e}"
            );
        }
    }
}
