//! The radial exchange-correlation scheme of the atom and of the PAW one-center terms (XC-SW,
//! D-2/D-2b): production is the variational scheme (`spherical::exchange_correlation`, the
//! scheme of the molecular PAW path) for the reference-atom SCF, the unscreening and the
//! one-center terms alike.
//!
//! This file holds the independent evidence that the scheme is right:
//!
//! * its potential is the functional derivative of its own discrete energy (finite differences of
//!   the energy in one node of the density, edge nodes included);
//! * it is within `CONTINUUM_GATES` of the continuum functional derivative evaluated with
//!   sixth-order derivatives, and the same potential without the gradient term is far off;
//! * the PBE potential decays to zero in the tail instead of holding a uniform-gas constant (a
//!   dataset's `v_local` is `-Zv/r` beyond its local radius by construction on every path,
//!   `paw::generate::ionic_tail`, checked per file by G14);
//! * the atom is solved with this scheme.
use mandacaru_math::Context;
use mandacaru_models::{relativity::Treatment, spherical, xc};
use mandacaru_paw::{generate::recipe::Recipe, generate::reference::solve_reference};
use std::f64::consts::PI;

fn context() -> Context {
    Context::new(Some(1), 1 << 30).unwrap()
}

fn atom_of(ctx: &Context, symbol: &str, functional: &str) -> mandacaru_models::atom::Atom {
    let recipe = Recipe::for_dataset(symbol, functional, Treatment::Scalar).unwrap();
    solve_reference(ctx, &recipe).unwrap()
}

/// A miss that is not a number fails every gate.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `dE/d rho_i / w_i` by a central difference of the discrete energy in node `i`, Richardson
/// extrapolated over the relative steps `1e-4` and `2e-4` (`w_i` is the node's quadrature
/// weight, half a step at the ends). The potential of the scheme must be this.
fn energy_derivative(
    ctx: &Context,
    r: &[f64],
    rho: &[f64],
    functional: &str,
    relativistic: bool,
    i: usize,
) -> f64 {
    let n = r.len();
    let energy = |v: f64| {
        let mut d = rho.to_vec();
        d[i] = v;
        spherical::exchange_correlation(ctx, r, &d, functional, relativistic)
            .unwrap()
            .energy
    };
    let central = |relative: f64| {
        let step = relative * rho[i];
        (energy(rho[i] + step) - energy(rho[i] - step)) / (2. * step)
    };
    let width = if i == 0 {
        0.5 * (r[1] - r[0])
    } else if i == n - 1 {
        0.5 * (r[n - 1] - r[n - 2])
    } else {
        0.5 * (r[i + 1] - r[i - 1])
    };
    let weight = 4. * PI * r[i] * r[i] * width;
    (4. * central(1e-4) - central(2e-4)) / 3. / weight
}

/// Gate of the finite-difference check, relative to `max(1, |v|)` (Ha): the energy is smooth in
/// one node of the density; the Richardson-extrapolated central difference leaves the
/// round-off of the energy difference divided by the node's weight (5e-7 to 2.3e-6 of the
/// potential, measured on oxygen and silicon), which a miss of the potential has to exceed to be seen.
const DERIVATIVE_GATE: f64 = 5e-6;

#[test]
fn the_potential_is_the_functional_derivative_of_the_energy_it_integrates() {
    let ctx = context();
    for (symbol, functional, relativistic) in [
        ("O", "pbe", false),
        ("O", "pbe", true),
        ("O", "lda", false),
        ("Si", "pbe", false),
    ] {
        let atom = atom_of(&ctx, symbol, functional);
        let (r, rho) = (atom.r.as_slice(), atom.density.as_slice());
        let v = spherical::exchange_correlation(&ctx, r, rho, functional, relativistic).unwrap();
        let n = r.len();
        // The edge nodes, the steep core region, the valence and a tail node above the floor.
        let tail = rho.iter().rposition(|d| *d > 1e-5).unwrap();
        let mut miss = 0f64;
        for i in [
            0,
            1,
            2,
            50,
            n / 40,
            n / 12,
            n / 6,
            n / 3,
            tail,
            n - 2,
            n - 1,
        ] {
            if rho[i] < 1e-6 {
                continue; // the round-off of the energy difference exceeds the node's share
            }
            let fd = energy_derivative(&ctx, r, rho, functional, relativistic, i);
            let at = v.potential.as_slice()[i];
            miss = worst(miss, (fd - at).abs() / at.abs().max(1.));
        }
        eprintln!(
            "{symbol} {functional} relativistic={relativistic}: worst relative miss {miss:.3e}"
        );
        assert!(miss <= DERIVATIVE_GATE, "{symbol} {functional}: {miss:e}");
    }
}

fn sixth(y: &[f64], i: usize, h: f64) -> f64 {
    (45. * (y[i + 1] - y[i - 1]) - 9. * (y[i + 2] - y[i - 2]) + (y[i + 3] - y[i - 3])) / (60. * h)
}

/// The continuum functional derivative `df/drho - (1/r^2) d/dr (r^2 df/d(drho/dr))` of a smooth
/// density on the uniform grid, with sixth-order derivatives: the slow, accurate reference.
fn continuum(r: &[f64], rho: &[f64], functional: &str) -> Vec<f64> {
    let (n, h) = (r.len(), r[1] - r[0]);
    let mut dfdrho = vec![0.; n];
    let mut flux = vec![0.; n];
    for i in 3..n - 3 {
        let g = sixth(rho, i, h);
        let (s, sigma) = (0.5 * rho[i], 0.25 * g * g);
        let (_, d) = xc::point_partials(
            mandacaru_models::Semilocal::parse(functional).unwrap(),
            [s, s, sigma, sigma, sigma, 0., 0.],
            false,
        )
        .unwrap();
        dfdrho[i] = 0.5 * (d[0] + d[1]);
        flux[i] = r[i] * r[i] * 0.5 * g * (d[2] + d[3] + d[4]);
    }
    (0..n)
        .map(|i| {
            if !(6..n - 6).contains(&i) {
                f64::NAN
            } else if functional == "lda" {
                dfdrho[i]
            } else {
                dfdrho[i] - sixth(&flux, i, h) / (r[i] * r[i])
            }
        })
        .collect()
}

/// Worst `|v - reference|` over the nodes with `lo <= r < hi`.
fn deviation(r: &[f64], v: &[f64], reference: &[f64], lo: f64, hi: f64) -> f64 {
    (0..r.len())
        .filter(|&i| r[i] >= lo && r[i] < hi && reference[i].is_finite())
        .map(|i| (v[i] - reference[i]).abs())
        .fold(0., worst)
}

/// Gates on the distance (Ha) to the continuum derivative, per window of the radius (Bohr), for
/// the variational scheme: measured O/Si 7.5e-5 / 5.0e-5 in `[0.2, 1)` (the cusp region; a
/// second-order difference on a grid of 0.0025 Bohr), 6.1e-7 / 1.8e-6 in `[1, 4)` and
/// 1.5e-7 / 2.4e-8 in `[4, 10)`.
const CONTINUUM_GATES: [(f64, f64, f64); 3] = [(0.2, 1., 1.5e-4), (1., 4., 3e-6), (4., 10., 5e-7)];

#[test]
fn the_variational_potential_is_close_to_the_continuum_derivative() {
    let ctx = context();
    for symbol in ["O", "Si"] {
        let atom = atom_of(&ctx, symbol, "pbe");
        let (r, rho) = (atom.r.as_slice(), atom.density.as_slice());
        let reference = continuum(r, rho, "pbe");
        let variational = spherical::exchange_correlation(&ctx, r, rho, "pbe", false).unwrap();
        for (lo, hi, gate) in CONTINUUM_GATES {
            let ours = deviation(r, variational.potential.as_slice(), &reference, lo, hi);
            eprintln!("{symbol} [{lo}, {hi}): variational {ours:.2e}");
            assert!(ours <= gate, "{symbol} [{lo}, {hi}): {ours:e} > {gate:e}");
        }
        // The control: the same potential without the gradient (flux) term is far off.
        let lda = spherical::exchange_correlation(&ctx, r, rho, "lda", false).unwrap();
        let blind = deviation(r, lda.potential.as_slice(), &reference, 1., 4.);
        eprintln!(
            "{symbol}: without the gradient term the miss is {blind:.2e} Ha ({:.0} gates)",
            blind / CONTINUUM_GATES[1].2
        );
        assert!(blind / CONTINUUM_GATES[1].2 > 100.0, "{blind:e}");
    }
}

#[test]
fn the_pbe_tail_decays_to_zero_instead_of_holding_the_uniform_gas_value() {
    let ctx = context();
    let atom = atom_of(&ctx, "O", "pbe");
    let (r, rho) = (atom.r.as_slice(), atom.density.as_slice());
    let variational = spherical::exchange_correlation(&ctx, r, rho, "pbe", false).unwrap();
    for x in [20.0, 25.0, 29.9] {
        let i = r.iter().position(|v| *v >= x).unwrap();
        let new = variational.potential.as_slice()[i];
        eprintln!(
            "O pbe r={:.1}: rho {:.2e}, variational {new:.3e}",
            r[i], rho[i]
        );
        assert_eq!(new, 0.0, "the variational tail beyond the floor");
    }
}

#[test]
fn the_atom_is_solved_with_the_variational_scheme() {
    let ctx = context();
    let production = atom_of(&ctx, "O", "pbe");
    assert!(production.converged);
    let rho = production
        .density
        .as_slice()
        .iter()
        .map(|d| d.max(0.))
        .collect::<Vec<_>>();
    // A scalar-relativistic atom is solved with the relativistic exchange factor.
    let relativistic = production.relativity.relativistic_exchange();
    assert!(
        relativistic,
        "the reference atom of a PAW dataset is scalar relativistic"
    );
    let field =
        spherical::exchange_correlation(&ctx, production.r.as_slice(), &rho, "pbe", relativistic)
            .unwrap();
    let own = field
        .potential
        .as_slice()
        .iter()
        .zip(production.xc.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0., worst);
    eprintln!("atom potential against its own scheme {own:?}");
    assert!(own <= 1e-12, "{own:?}");
}
