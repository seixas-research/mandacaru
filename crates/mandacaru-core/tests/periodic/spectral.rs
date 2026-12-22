//! The Lehmann spectral function (`molecular::spectral`) against an exact diagonalization of a
//! Hubbard ring, built from the library's own Jordan-Wigner ladder operators.
use mandacaru_algebra::{Basis, Encoding, Operator};
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    spectral::lehmann, spectral::lorentzian, spectral::Poles, transform::Model,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

/// A ring of `m` sites, hopping `-t`, on-site `U`.
fn hubbard(ctx: &Context, m: usize, t: f64, u: f64, particles: [usize; 2]) -> Model {
    let mut one = ctx.allocate::<C64>(m * m).unwrap();
    for p in 0..m {
        for q in [(p + 1) % m, (p + m - 1) % m] {
            one.as_mut_slice()[p * m + q] = C64::new(-t, 0.);
        }
    }
    let mut two = ctx.allocate::<C64>(m * m * m * m).unwrap();
    for p in 0..m {
        two.as_mut_slice()[((p * m + p) * m + p) * m + p] = C64::new(u, 0.);
    }
    Model::new(ctx, m, particles, one, two, 0., false).unwrap()
}

/// The ground state of `model` in its sector, as `(occupations, amplitude)` pairs.
fn ground(ctx: &Context, model: &Model) -> (f64, Vec<(u64, C64)>) {
    let encoding = Encoding::new("jordan_wigner", 2 * model.m, model.particles).unwrap();
    let basis = Basis::new(ctx, &encoding, true).unwrap();
    let h = model.operator(ctx, "jordan_wigner").unwrap();
    let d = basis.len();
    let dense = h.dense(ctx, &basis).unwrap();
    let (values, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    assert!(
        values[1] - values[0] > 1e-6,
        "the test needs a nondegenerate ground state"
    );
    let state = basis
        .indices
        .as_slice()
        .iter()
        .enumerate()
        .map(|(i, &ket)| (ket, vectors[(i, 0)]))
        .collect();
    (values[0], state)
}

/// Brute-force Lehmann sum: the library's ladder operators on the whole register, the
/// `N +- 1` sector Hamiltonians diagonalized densely.
fn brute(
    ctx: &Context,
    model: &Model,
    state: &[(u64, C64)],
    w: &[C64],
    sigma: usize,
    dagger: bool,
) -> Poles {
    let m = model.m;
    let n = 2 * m;
    let register = Basis::register(ctx, n).unwrap();
    let plain = Encoding::plain("jordan_wigner", n).unwrap();
    let mut op: Option<Operator> = None;
    for (p, &c) in w.iter().enumerate() {
        let ladder = plain.ladder(ctx, p + sigma * m, dagger).unwrap();
        let c = if dagger { c } else { c.conj() };
        op = Some(match op {
            None => Operator::new(ctx, n, &[])
                .unwrap()
                .add(ctx, &ladder, c)
                .unwrap(),
            Some(o) => o.add(ctx, &ladder, c).unwrap(),
        });
    }
    let mut full = vec![C64::default(); 1 << n];
    for &(ket, a) in state {
        full[ket as usize] = a;
    }
    let image = op.unwrap().apply(ctx, &register, &full).unwrap();
    let h = model.operator(ctx, "jordan_wigner").unwrap();
    let e0: f64 = {
        let applied = h.apply(ctx, &register, &full).unwrap();
        full.iter()
            .zip(applied.as_slice())
            .map(|(a, b)| (a.conj() * b).re)
            .sum()
    };
    let mut target = model.particles;
    if dagger {
        target[sigma] += 1;
    } else {
        target[sigma] -= 1;
    }
    let encoding = Encoding::new("jordan_wigner", n, target).unwrap();
    let basis = Basis::new(ctx, &encoding, true).unwrap();
    let d = basis.len();
    let dense = h.dense(ctx, &basis).unwrap();
    let (values, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    let mut poles = Poles::default();
    for j in 0..d {
        let overlap: C64 = basis
            .indices
            .as_slice()
            .iter()
            .enumerate()
            .map(|(i, &ket)| vectors[(i, j)].conj() * image.as_slice()[ket as usize])
            .sum();
        poles.energies.push(if dagger {
            values[j] - e0
        } else {
            e0 - values[j]
        });
        poles.weights.push(overlap.norm_sqr());
    }
    poles
}

fn plane_wave(m: usize, k: f64) -> Vec<C64> {
    (0..m)
        .map(|p| C64::from_polar(1. / (m as f64).sqrt(), 2. * PI * k * p as f64))
        .collect()
}

#[test]
fn the_lehmann_sum_matches_a_brute_force_diagonalization_of_a_hubbard_ring() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let model = hubbard(&ctx, 4, 1.0, 4.0, [1, 1]);
    let (energy, state) = ground(&ctx, &model);
    let operators: Vec<_> = (0..4).map(|j| plane_wave(4, j as f64 / 4.)).collect();
    let spectral = lehmann(&ctx, &model, [1, 1], &state, &operators, 400).unwrap();
    assert!((spectral.ground_energy - energy).abs() < 1e-12);
    let axis: Vec<f64> = (0..801).map(|i| -10. + i as f64 * 0.025).collect();
    for (o, w) in operators.iter().enumerate() {
        for sigma in 0..2 {
            for dagger in [true, false] {
                let reference = brute(&ctx, &model, &state, w, sigma, dagger);
                let ours = if dagger {
                    &spectral.addition[o][sigma]
                } else {
                    &spectral.removal[o][sigma]
                };
                assert!((ours.weight() - reference.weight()).abs() < 1e-12);
                let a = lorentzian(&[ours], &axis, 0.05).unwrap();
                let b = lorentzian(&[&reference], &axis, 0.05).unwrap();
                let error = a
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f64, f64::max);
                assert!(error < 1e-9, "k {o} spin {sigma} add {dagger}: {error:e}");
            }
            // The sum rule {c, c+} = 1 for a normalized operator.
            let total = spectral.addition[o][sigma].weight() + spectral.removal[o][sigma].weight();
            assert!((total - 1.).abs() < 1e-12, "sum rule {total}");
        }
    }
}

#[test]
fn a_determinant_of_the_tight_binding_ring_has_one_pole_per_k_at_its_band_energy() {
    // U = 0: the ground state is a Slater determinant of plane waves and A(k, omega) is a single
    // delta at eps(k) = -2 t cos(2 pi k) relative to the chemical potential of the state.
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let m = 6;
    let t = 0.7;
    // Two electrons per spin: k = 0 and one of the k = +-1/6 pair is degenerate, so use one per
    // spin, the closed shell k = 0.
    let model = hubbard(&ctx, m, t, 0., [1, 1]);
    let (energy, state) = ground(&ctx, &model);
    let band = |k: f64| -2. * t * (2. * PI * k).cos();
    assert!((energy - 2. * band(0.)).abs() < 1e-12);
    for j in 0..m {
        let k = j as f64 / m as f64;
        let w = plane_wave(m, k);
        let spectral = lehmann(&ctx, &model, [1, 1], &state, &[w], 64).unwrap();
        let (occupied, empty) = (&spectral.removal[0][0], &spectral.addition[0][0]);
        if j == 0 {
            assert!((occupied.weight() - 1.).abs() < 1e-12 && empty.weight() < 1e-24);
            // Removing the k = 0 electron costs eps(0): the pole sits at E0 - E(N-1) = eps(0).
            let pole = occupied.energies[occupied.weights.iter().position(|&w| w > 0.5).unwrap()];
            assert!((pole - band(0.)).abs() < 1e-12, "{pole}");
        } else {
            assert!((empty.weight() - 1.).abs() < 1e-12 && occupied.weight() < 1e-24);
            let pole = empty.energies[empty.weights.iter().position(|&w| w > 0.5).unwrap()];
            assert!(
                (pole - band(k)).abs() < 1e-12,
                "k {k}: {pole} vs {}",
                band(k)
            );
        }
    }
}

#[test]
fn a_short_krylov_space_keeps_the_sum_rule_and_the_first_moment() {
    // Gauss quadrature with K vectors reproduces the moments of order < 2K exactly.
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let model = hubbard(&ctx, 4, 1.0, 2.5, [1, 1]);
    let (_, state) = ground(&ctx, &model);
    let w = plane_wave(4, 0.25);
    let exact = lehmann(&ctx, &model, [1, 1], &state, std::slice::from_ref(&w), 400).unwrap();
    let short = lehmann(&ctx, &model, [1, 1], &state, &[w], 2).unwrap();
    for sigma in 0..2 {
        for (a, b) in [
            (&exact.addition[0][sigma], &short.addition[0][sigma]),
            (&exact.removal[0][sigma], &short.removal[0][sigma]),
        ] {
            assert!(b.energies.len() <= 2);
            assert!((a.weight() - b.weight()).abs() < 1e-12);
            let moment = |p: &Poles, order: i32| -> f64 {
                p.energies
                    .iter()
                    .zip(&p.weights)
                    .map(|(e, w)| w * e.powi(order))
                    .sum()
            };
            for order in 1..4 {
                assert!(
                    (moment(a, order) - moment(b, order)).abs() < 1e-9,
                    "moment {order}"
                );
            }
        }
    }
}

/// The Lehmann sum in float32: the state, the coefficients, the sector Hamiltonians and the
/// Lanczos vectors are float32 and the poles come back as float32. The per-type bounds are 64
/// float32 epsilons per unit of the quantity (a hundred for the Lorentzian trace); the measured
/// differences are printed.
#[test]
fn the_lehmann_sum_runs_in_float32_and_agrees_with_float64_to_float32_rounding() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let model = hubbard(&ctx, 4, 1.0, 4.0, [1, 1]);
    let (energy, state) = ground(&ctx, &model);
    let operators: Vec<_> = (0..4).map(|j| plane_wave(4, j as f64 / 4.)).collect();
    let wide = lehmann(&ctx, &model, [1, 1], &state, &operators, 400).unwrap();
    let narrow_state: Vec<(u64, Complex<f32>)> = state
        .iter()
        .map(|&(ket, c)| (ket, Complex::new(c.re as f32, c.im as f32)))
        .collect();
    let narrow_operators: Vec<Vec<Complex<f32>>> = operators
        .iter()
        .map(|w| {
            w.iter()
                .map(|c| Complex::new(c.re as f32, c.im as f32))
                .collect()
        })
        .collect();
    // The model in float32 too (every number rounded once): the sum has one scalar.
    let narrow_model = model.converted::<f32>(&ctx).unwrap();
    let narrow = lehmann::<f32>(
        &ctx,
        &narrow_model,
        [1, 1],
        &narrow_state,
        &narrow_operators,
        400,
    )
    .unwrap();
    let bound = 64. * f64::from(f32::EPSILON);
    let energy_difference = (f64::from(narrow.ground_energy) - energy).abs();
    println!(
        "float32 ground energy: {energy_difference:.3e} (bound {:.3e})",
        bound * energy.abs()
    );
    assert!(energy_difference < bound * energy.abs());
    let axis: Vec<f32> = (0..801).map(|i| -10. + i as f32 * 0.025).collect();
    let axis_wide: Vec<f64> = axis.iter().map(|&x| f64::from(x)).collect();
    let (mut weights, mut traces) = (0f64, 0f64);
    for o in 0..operators.len() {
        for sigma in 0..2 {
            let total = narrow.addition[o][sigma].weight() + narrow.removal[o][sigma].weight();
            weights = weights.max((f64::from(total) - 1.).abs());
            for (a, b) in [
                (&narrow.addition[o][sigma], &wide.addition[o][sigma]),
                (&narrow.removal[o][sigma], &wide.removal[o][sigma]),
            ] {
                let low = lorentzian(&[a], &axis, 0.05f32).unwrap();
                let high = lorentzian(&[b], &axis_wide, 0.05).unwrap();
                for (x, y) in low.iter().zip(&high) {
                    traces = traces.max((f64::from(*x) - y).abs());
                }
            }
        }
    }
    println!(
        "float32 sum rule: {weights:.3e} (bound {bound:.3e}); float32 Lorentzian trace: {traces:.3e} (bound {:.3e})",
        bound * 100.
    );
    assert!(weights < bound);
    // A pole of unit weight peaks at 1 / (pi eta) = 6.4 and moves along the slope of its line
    // with the rounding of its energy: the trace's bound is a hundred of the per-unit bounds.
    assert!(traces < bound * 100.);
}
