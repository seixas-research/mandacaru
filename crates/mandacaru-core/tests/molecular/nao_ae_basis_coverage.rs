//! Coverage of the default `NAO-AE` basis across the periodic table: one element per block at
//! every tier, with and without the scalar-relativistic reference atom. A sweep of every
//! element from hydrogen to radon (516 builds) found no failure; these tests keep one element
//! of each block (the sweep is the example `nao_ae_sweep` of `mandacaru-basis`).
use mandacaru_basis::radial::Table;
use mandacaru_math::Context;
use std::sync::Arc;

type Built = Vec<(usize, Arc<Table>)>;

fn build(ctx: &Context, z: u8, tier: u8, relativity: &str) -> Built {
    let spec = serde_json::json!({
        "name": "NAO-AE", "tier": tier, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
        "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
        "tail_norm": 1e-4, "integration_level": 1, "relativity": relativity, "extra": null
    });
    mandacaru_basis::nao_ae::build(ctx, z, &spec).unwrap()
}

/// Every function of a channel is orthonormal to the others of its `l`, vanishes at the wall
/// and has a finite energy: the three-pass Gram-Schmidt left no dependent or damaged function.
fn check_channels(z: u8, built: &Built) {
    for (i, (la, a)) in built.iter().enumerate() {
        assert!(a.energy.is_finite(), "{z}");
        assert!(
            (a.radius() - 7.558).abs() < 1e-9,
            "{z}: wall {}",
            a.radius()
        );
        for (lb, b) in built.iter().skip(i) {
            if la != lb {
                continue;
            }
            let h = a.step;
            let overlap: f64 = a
                .values
                .as_slice()
                .iter()
                .zip(b.values.as_slice())
                .enumerate()
                .map(|(k, (x, y))| {
                    // The generator's trapezoid rule: the first node (r = h) carries half weight.
                    x * y * ((k as f64) * h).powi(2) * if k == 1 { 0.5 } else { 1. }
                })
                .sum::<f64>()
                * h;
            let want = if std::ptr::eq(a.as_ref(), b.as_ref()) {
                1.
            } else {
                0.
            };
            assert!(
                (overlap - want).abs() < 1e-5,
                "{z} l={la}: overlap {overlap}"
            );
        }
    }
}

fn counts(built: &Built) -> [usize; 5] {
    let mut c = [0usize; 5];
    for (l, _) in built {
        c[(*l).min(4)] += 1;
    }
    c
}

/// One element: the minimal basis is the atom's occupied shells, every tier adds functions, the
/// 1s level is near the hydrogenic `-Z^2/2` and the scalar-relativistic one lies below the plain
/// one.
fn element(z: u8, minimal: usize, scalar_tiers: &[u8]) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut previous = 0;
    for tier in 0u8..=2 {
        let plain = build(&ctx, z, tier, "none");
        check_channels(z, &plain);
        if tier == 0 {
            assert_eq!(plain.len(), minimal, "{z}: minimal basis");
        }
        assert!(plain.len() > previous, "{z}: tier {tier} adds functions");
        previous = plain.len();
        let lowest = |b: &Built| {
            b.iter()
                .map(|(_, t)| t.energy)
                .fold(f64::INFINITY, f64::min)
        };
        let zf = z as f64;
        assert!(
            lowest(&plain) < -0.3 * zf * zf,
            "{z}: 1s {}",
            lowest(&plain)
        );
        assert!(
            lowest(&plain) > -0.5 * zf * zf,
            "{z}: 1s {}",
            lowest(&plain)
        );
        if scalar_tiers.contains(&tier) {
            let scalar = build(&ctx, z, tier, "scalar");
            assert_eq!(counts(&scalar), counts(&plain), "{z}: scalar channels");
            check_channels(z, &scalar);
            assert!(
                lowest(&scalar) < lowest(&plain),
                "{z}: scalar 1s lies below"
            );
        }
    }
}

#[test]
fn the_s_block_element_sodium_builds_at_every_tier_and_relativity() {
    element(11, 4, &[0, 1, 2]);
}

#[test]
fn the_p_block_element_silicon_builds_at_every_tier_and_relativity() {
    element(14, 5, &[0, 1, 2]);
}

#[test]
fn the_d_block_element_iron_builds_at_every_tier_and_relativity() {
    element(26, 7, &[0, 1, 2]);
}

#[test]
fn the_f_block_element_cerium_builds_at_every_tier_and_relativity() {
    // Scalar-relativistic reference atoms of Z > 50 take several seconds: the top tier only.
    element(58, 13, &[2]);
}

#[test]
fn the_heavy_d_block_element_mercury_builds_with_g_and_h_functions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let plain = build(&ctx, 80, 2, "none");
    check_channels(80, &plain);
    // 4f is valence-like for mercury: the top tier carries a g and an h polarization shell.
    assert!(counts(&plain)[4] >= 1);
    let scalar = build(&ctx, 80, 2, "scalar");
    assert_eq!(counts(&scalar), counts(&plain));
    let lowest = |b: &Built| {
        b.iter()
            .map(|(_, t)| t.energy)
            .fold(f64::INFINITY, f64::min)
    };
    assert!(lowest(&scalar) < lowest(&plain));
}

/// The mean radius `<r>` (Bohr) of the most extended function of angular momentum `l`.
fn outermost_radius(built: &Built, l: usize) -> f64 {
    built
        .iter()
        .filter(|(m, _)| *m == l)
        .map(|(_, t)| {
            let h = t.step;
            let (mut num, mut den) = (0., 0.);
            for (k, v) in t.values.as_slice().iter().enumerate().skip(1) {
                let r = k as f64 * h;
                num += v * v * r.powi(3);
                den += v * v * r * r;
            }
            num / den
        })
        .fold(0., f64::max)
}

#[test]
fn bromine_has_a_valence_d_and_copper_a_valence_p_polarization_function_at_tier_one() {
    // The 3d shell of bromine and of copper makes `l_max` 2, but the valence of bromine is 4p and
    // that of copper 4s: their polarization functions are a d and a p function at the radius of
    // the outermost shell (without them Br2 was 0.09 A too long at the PBE level and the metals
    // had no p function beyond the core).
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let bromine = build(&ctx, 35, 1, "none");
    let d = outermost_radius(&bromine, 2);
    assert!(d > 2.0, "{d}");
    let copper = build(&ctx, 29, 1, "none");
    let p = outermost_radius(&copper, 1);
    assert!(p > 2.0, "{p}");
    // The tier-0 basis is the atom: its d shell of bromine is the compact 3d one.
    let minimal = build(&ctx, 35, 0, "none");
    assert!(outermost_radius(&minimal, 2) < 1.5);
}

#[test]
fn the_valence_tail_keeps_the_wall_off_the_diffuse_valence_shell_of_lithium() {
    // The default onset (3 A) lifts the 2s level of lithium by 29 mHa; `valence_tail` moves the
    // wall out to where the free 2s shell holds 1 % of its charge, and the level is within 5 mHa
    // of the free atom's. Without the key the table is the old one.
    use mandacaru_models::atom::{self, AtomOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = AtomOptions {
        points: 4000,
        r_max: 25.,
        max_iterations: 200,
        tolerance: 1e-8,
        mixing: 0.3,
    };
    let free = atom::solve(&ctx, 3, &options, None, None).unwrap();
    let level = |tail: Option<f64>| {
        let spec = serde_json::json!({
            "name": "NAO-AE", "tier": 0, "onset": 5.669, "width": 1.889, "wall_radius": 7.558,
            "scale": 1.0, "points": 4000, "r_max": 25.0, "linear_dependence_tol": 1e-4,
            "tail_norm": 1e-4, "integration_level": 1, "relativity": "none", "extra": null,
            "valence_tail": tail
        });
        let built = mandacaru_basis::nao_ae::build(&ctx, 3, &spec).unwrap();
        built
            .iter()
            .map(|(_, t)| t.energy)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let valence = free.eigenvalues[1];
    let squeezed = level(None) - valence;
    let freed = level(Some(0.01)) - valence;
    assert!(squeezed > 0.02, "{squeezed}");
    assert!((0. ..0.005).contains(&freed), "{freed}");
}
