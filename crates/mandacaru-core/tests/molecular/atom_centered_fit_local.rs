//! The localized density fit of the exact exchange of an all-electron molecule (`"fit"` with
//! method `"ri-lvl"`, `two_body={"method": "ri-lvl"}`): the energy and force follow the full
//! Coulomb-metric fit and the pivoted-Cholesky route within the fit's error, an open shell and the
//! screened `hse06` interaction are fitted the same way, a compressed bond is pushed apart, the
//! mirror symmetry of water holds, two atoms beyond each other's orbital walls do not interact
//! through the fit, and the float32 route follows the float64 one.
use super::atom_centered_fit::{diatomic, geometry, hybrid, BOHR};
use mandacaru_math::{Context, Geometry, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn spec(size: (u8, u8), level: u8, method: Option<&str>) -> String {
    let (zeta, pol) = size;
    let fit = method.map_or(String::new(), |m| format!(r#","fit":{{"method":"{m}"}}"#));
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"reference_functional":"pbe"{fit}}}"#
    )
}

fn integrals(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    size: (u8, u8),
    level: u8,
    method: Option<&str>,
) -> MolecularIntegrals {
    let geometry = geometry(numbers, positions);
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        &spec(size, level, method),
        "spectral",
        None,
    )
    .unwrap()
}

const METHODS: [Option<&str>; 3] = [None, Some("ri-v"), Some("ri-lvl")];

/// `(energy, exact exchange, gradient)` of the unrestricted hybrid `xc` with `(up, down)` electrons.
fn open_shell(
    integrals: &MolecularIntegrals,
    xc: &str,
    (up, down): (usize, usize),
) -> (f64, f64, Vec<f64>) {
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    let state = integrals.kohn_sham(xc, [up, down], true, &options).unwrap();
    assert!(state.converged);
    (
        state.electronic_energy + integrals.nuclear,
        integrals.exact_exchange_energy(&state).unwrap().unwrap(),
        integrals
            .gradient(&state)
            .unwrap()
            .total
            .as_slice()
            .to_vec(),
    )
}

#[test]
fn the_local_fit_hybrid_energy_and_force_follow_the_pair_route_and_the_full_fit() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([7, 7], 0.95);
    let [pair, full, local] = METHODS.map(|method| {
        hybrid(
            &integrals(&ctx, &numbers, &at, (1, 0), 0, method),
            "pbe0",
            7,
            true,
        )
    });
    println!("pbe0 N2 SZ: pair {pair:?}\nri-v {full:?}\nri-lvl {local:?}");
    // The localized fit differs from the full fit by the locality of the fit, and both from the
    // pair route by the (shared) quadrature of the fit.
    assert!((full.0 - local.0).abs() < 1e-3, "{} {}", full.0, local.0);
    assert!((pair.0 - local.0).abs() < 1e-2, "{} {}", pair.0, local.0);
    assert!(local.1 < -1. && (pair.1 - local.1).abs() < 1e-2);
    for ((x, y), z) in pair.2.iter().zip(&full.2).zip(&local.2) {
        assert!((x - z).abs() < 1e-4 && (y - z).abs() < 1e-4, "{x} {y} {z}");
    }
    // A compressed bond is pushed apart, and the forces on the two atoms cancel.
    assert!(local.2[5] < -0.05, "{}", local.2[5]);
    assert!((local.2[2] + local.2[5]).abs() < 1e-6);
}

#[test]
fn the_local_fit_force_of_water_keeps_the_mirror_symmetry() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let r = 0.97 * BOHR;
    let half = 52.0f64.to_radians();
    let at = [
        [0., 0., 0.],
        [r * half.sin(), 0., r * half.cos()],
        [-r * half.sin(), 0., r * half.cos()],
    ];
    let (_, _, g) = hybrid(
        &integrals(&ctx, &[8, 1, 1], &at, (1, 0), 0, Some("ri-lvl")),
        "pbe0",
        5,
        true,
    );
    assert!(
        (g[3] + g[6]).abs() < 1e-5 && (g[5] - g[8]).abs() < 1e-5,
        "{g:?}"
    );
    assert!(g[1].abs() < 1e-6 && g[4].abs() < 1e-6);
    assert!(g.iter().step_by(3).sum::<f64>().abs() < 1e-5);
}

#[test]
fn the_local_fit_of_an_open_shell_follows_the_pair_route() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // The hydroxyl radical: five electrons up, four down.
    let at = [[0., 0., 0.], [0., 0., 0.97 * BOHR]];
    let [pair, full, local] = METHODS.map(|method| {
        open_shell(
            &integrals(&ctx, &[8, 1], &at, (1, 0), 0, method),
            "pbe0",
            (5, 4),
        )
    });
    println!("pbe0 OH SZ: pair {pair:?}\nri-v {full:?}\nri-lvl {local:?}");
    for fit in [&full, &local] {
        assert!((pair.0 - fit.0).abs() < 1e-2, "{} {}", pair.0, fit.0);
        assert!(fit.1 < -1. && (pair.1 - fit.1).abs() < 1e-2);
        for (x, y) in pair.2.iter().zip(&fit.2) {
            assert!((x - y).abs() < 1e-3, "{x} {y}");
        }
        // The forces on the two atoms cancel.
        assert!((fit.2[2] + fit.2[5]).abs() < 1e-5);
    }
}

#[test]
fn the_screened_fits_follow_the_pair_route_of_the_hse06_hybrid_force() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([7, 7], 0.95);
    let [pair, full, local] = METHODS.map(|method| {
        hybrid(
            &integrals(&ctx, &numbers, &at, (1, 0), 0, method),
            "hse06",
            7,
            true,
        )
    });
    println!("hse06 N2 SZ: pair {pair:?}\nri-v {full:?}\nri-lvl {local:?}");
    for fit in [&full, &local] {
        assert!((pair.0 - fit.0).abs() < 1e-2, "{} {}", pair.0, fit.0);
        assert!(fit.1 < -0.5 && (pair.1 - fit.1).abs() < 1e-2);
        for (x, y) in pair.2.iter().zip(&fit.2) {
            assert!((x - y).abs() < 1e-3, "{x} {y}");
        }
        // The compressed bond is pushed apart.
        assert!(fit.2[5] < -0.05, "{}", fit.2[5]);
    }
}

#[test]
fn two_atoms_beyond_each_others_walls_do_not_interact_through_the_local_fit() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let single = hybrid(
        &integrals(&ctx, &[2], &[[0.; 3]], (1, 0), 0, Some("ri-lvl")),
        "pbe0",
        1,
        false,
    );
    // The walls are 6 Bohr: at 13 Bohr no pair density of the two atoms is nonzero, so the
    // localized fit has no block between them, and the exact exchange is the sum of the atoms'.
    // (The total energy is not: the Hartree and nuclear terms of two neutral atoms carry the
    // grid's own residual of 1 mHa, which every route shares.)
    let apart = hybrid(
        &integrals(
            &ctx,
            &[2, 2],
            &[[0., 0., -6.5], [0., 0., 6.5]],
            (1, 0),
            0,
            Some("ri-lvl"),
        ),
        "pbe0",
        2,
        false,
    );
    println!("He: {single:?}\nHe2 apart: {apart:?}");
    assert!(
        (apart.1 - 2. * single.1).abs() < 1e-5,
        "{} {}",
        apart.1,
        2. * single.1
    );
    assert!(apart.1 < 2. * single.1 + 1e-5 && single.1 < -0.1);
}

#[test]
fn a_density_fit_of_a_pure_functional_raises() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([1, 1], 0.74);
    for method in ["ri-v", "ri-lvl"] {
        let fitted = integrals(&ctx, &numbers, &at, (1, 0), 0, Some(method));
        let error = fitted
            .kohn_sham("pbe", [1, 1], false, &ScfOptions::default())
            .err()
            .expect("a pure functional has no exact exchange to fit");
        assert!(error.to_string().contains("exact exchange"), "{error}");
    }
}

#[test]
fn the_float32_local_fit_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([1, 1], 0.74);
    let wide = hybrid(
        &integrals(&ctx, &numbers, &at, (2, 1), 1, Some("ri-lvl")),
        "pbe0",
        1,
        false,
    );
    let geometry: Geometry = geometry(&numbers, &at);
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let narrow = MolecularIntegrals::<f32>::new_in(
        &ctx,
        geometry,
        grid,
        &spec((2, 1), 1, Some("ri-lvl")),
        "spectral",
        None,
    )
    .unwrap();
    let options = ScfOptions {
        tolerance: 1e-5,
        ..Default::default()
    };
    let state = narrow.kohn_sham("pbe0", [1, 1], false, &options).unwrap();
    let energy = f64::from(state.electronic_energy) + f64::from(narrow.nuclear);
    println!("float32 {energy} float64 {}", wide.0);
    assert!(state.converged);
    assert!((energy - wide.0).abs() < 5e-5, "{energy} {}", wide.0);
    let exchange = f64::from(narrow.exact_exchange_energy(&state).unwrap().unwrap());
    assert!((exchange - wide.1).abs() < 5e-5, "{exchange} {}", wide.1);
}
