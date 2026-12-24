//! The density fit of the exact exchange of an all-electron molecule (`"fit"` in the `NAO-AE`
//! specification, `two_body={"method": "ri-v"}`): the fit reproduces the two-electron integrals
//! of an atom, a hybrid energy and force follow the pivoted-Cholesky route within the error of
//! the grid both are quadratures on, the force restores a compressed bond, and the float32 route
//! follows the float64 one.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

pub(super) const BOHR: f64 = 1.0 / 0.529177210903;

fn spec(size: (u8, u8), level: u8, fit: bool) -> String {
    let (zeta, pol) = size;
    let fit = if fit {
        r#","fit":{"method":"ri-v"}"#
    } else {
        ""
    };
    format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"reference_functional":"pbe"{fit}}}"#
    )
}

pub(super) fn geometry(numbers: &[u8], positions: &[[f64; 3]]) -> Geometry {
    Geometry::new(
        numbers.to_vec(),
        positions.iter().map(|p| p.map(|v| v + 10.)).collect(),
        [[20., 0., 0.], [0., 20., 0.], [0., 0., 20.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap()
}

fn integrals(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    size: (u8, u8),
    level: u8,
    fit: bool,
) -> MolecularIntegrals {
    let geometry = geometry(numbers, positions);
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        &spec(size, level, fit),
        "spectral",
        None,
    )
    .unwrap()
}

pub(super) fn diatomic(numbers: [u8; 2], angstrom: f64) -> (Vec<u8>, Vec<[f64; 3]>) {
    (
        numbers.to_vec(),
        vec![[0., 0., 0.], [0., 0., angstrom * BOHR]],
    )
}

/// `(total energy, exact-exchange energy, gradient)` of the closed-shell hybrid `xc` (the
/// gradient empty when `forces` is off).
pub(super) fn hybrid(
    integrals: &MolecularIntegrals,
    xc: &str,
    pairs: usize,
    forces: bool,
) -> (f64, f64, Vec<f64>) {
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham(xc, [pairs, pairs], false, &options)
        .unwrap();
    assert!(state.converged);
    let exchange = integrals.exact_exchange_energy(&state).unwrap().unwrap();
    let gradient = if forces {
        integrals
            .gradient(&state)
            .unwrap()
            .total
            .as_slice()
            .to_vec()
    } else {
        vec![]
    };
    (
        state.electronic_energy + integrals.nuclear,
        exchange,
        gradient,
    )
}

#[test]
fn the_fit_reproduces_the_two_electron_integrals_of_an_atom() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let at = [[0.; 3]];
    let exact = integrals(&ctx, &[10], &at, (2, 1), 2, false);
    let fitted = integrals(&ctx, &[10], &at, (2, 1), 2, true);
    let (a, b) = (exact.grid_eri().unwrap(), fitted.grid_eri().unwrap());
    let m = exact.m();
    let (mut worst, mut largest) = (0f64, 0f64);
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let (x, y) = (a.value(p, q, r, s), b.value(p, q, r, s));
                    worst = worst.max((x - y).abs());
                    largest = largest.max(x.abs());
                }
            }
        }
    }
    println!("atom integrals: largest {largest:.4}, worst error {worst:.3e}");
    assert!(worst < 3e-5 * largest, "{worst:e} against {largest:e}");
}

#[test]
fn the_fit_hybrid_energy_and_force_follow_the_pair_route() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([7, 7], 0.95);
    let exact = hybrid(
        &integrals(&ctx, &numbers, &at, (1, 0), 0, false),
        "pbe0",
        7,
        true,
    );
    let fitted = hybrid(
        &integrals(&ctx, &numbers, &at, (1, 0), 0, true),
        "pbe0",
        7,
        true,
    );
    println!("pbe0 N2 SZ: pair route {exact:?}\nfit {fitted:?}");
    assert!(
        (exact.0 - fitted.0).abs() < 3e-3,
        "{} {}",
        exact.0,
        fitted.0
    );
    // The exchange energy is the term the total carries: negative, and the same to the fit's error.
    assert!(fitted.1 < -1. && (exact.1 - fitted.1).abs() < 3e-3);
    for (x, y) in exact.2.iter().zip(&fitted.2) {
        assert!((x - y).abs() < 1e-3, "{x} {y}");
    }
    // A compressed bond: the force pushes the atoms apart (the energy falls with the distance
    // between them), and the forces on the two atoms cancel.
    assert!(fitted.2[5] < -0.05, "{}", fitted.2[5]);
    assert!((fitted.2[2] + fitted.2[5]).abs() < 1e-6);
}

#[test]
fn the_fit_force_of_water_keeps_the_mirror_symmetry() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let r = 0.97 * BOHR;
    let half = 52.0f64.to_radians();
    let at = [
        [0., 0., 0.],
        [r * half.sin(), 0., r * half.cos()],
        [-r * half.sin(), 0., r * half.cos()],
    ];
    let (_, _, g) = hybrid(
        &integrals(&ctx, &[8, 1, 1], &at, (1, 0), 0, true),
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
fn the_screened_fit_follows_the_pair_route_of_the_hse06_hybrid_and_restores_a_bond() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([1, 1], 0.55);
    let exact = hybrid(
        &integrals(&ctx, &numbers, &at, (2, 1), 0, false),
        "hse06",
        1,
        false,
    );
    let fitted = hybrid(
        &integrals(&ctx, &numbers, &at, (2, 1), 0, true),
        "hse06",
        1,
        true,
    );
    println!("hse06 H2 DZP: pair route {exact:?}\nfit {fitted:?}");
    assert!(
        (exact.0 - fitted.0).abs() < 5e-5,
        "{} {}",
        exact.0,
        fitted.0
    );
    assert!((exact.1 - fitted.1).abs() < 5e-5);
    assert!(fitted.2[5] < -0.05, "{}", fitted.2[5]);
    assert!((fitted.2[2] + fitted.2[5]).abs() < 1e-6);
}

#[test]
fn the_float32_fit_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (numbers, at) = diatomic([1, 1], 0.74);
    let wide = hybrid(
        &integrals(&ctx, &numbers, &at, (2, 1), 1, true),
        "pbe0",
        1,
        false,
    );
    let geometry = geometry(&numbers, &at);
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let narrow = MolecularIntegrals::<f32>::new_in(
        &ctx,
        geometry,
        grid,
        &spec((2, 1), 1, true),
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
