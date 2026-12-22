//! The sphere terms of a screened hybrid, one by one, for one atom at its reference density
//! (`screened_atom::screened_hybrid`), against the all-electron quantity each stands for:
//!
//! * the compensation of the short-range exchange: the sphere's pair-pair tensor is built inside
//!   the sphere, and the smooth side's compensation charges match the multipoles of the
//!   all-electron pair densities only for the Coulomb kernel, so the `erf(omega R)/R` part of the
//!   kernel leaves a cross term with whatever lies outside. It is measured against the same tensor
//!   on the whole radial range;
//! * the semilocal terms (the hole model's short-range exchange removed, `hole(0) - PBE_x` put in),
//!   linearized about the reference atom, against their exact evaluation at a rescaled shell;
//! * the sum of all terms on the all-electron side alone (valence only, exact radial kernels, no
//!   grid): the HSE06 - PBE of the reference density, against the all-electron value computed
//!   independently (Gaussian basis, PBE orbitals).
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the tests.
use mandacaru_math::{spline::simpson_weights, Context};
use mandacaru_paw::{
    multipole::shape_at,
    onecenter::Basis,
    onecenter_radial::long_range_radial_kernel,
    pair_tables::{layout, pair_tensor, ChannelView, Projector, SpeciesView, Tables},
    record::PawDataset,
    screened_atom::{screened_hybrid, LongRange},
    species_tables::SpeciesTables,
};
use nalgebra::DMatrix;
use std::path::PathBuf;

const OMEGA: f64 = 0.11;
const HA_MEV: f64 = 27211.386245988;

fn read(ctx: &Context, set: &str, symbol: &str) -> PawDataset {
    let root = std::env::var_os("MANDACARU_PAW_PATH").unwrap();
    PawDataset::read(
        ctx,
        &PathBuf::from(root).join(format!("{set}/{symbol}.parquet")),
    )
    .unwrap()
}

fn linear(x: &[f64], y: &[f64], at: f64) -> f64 {
    let i = x.partition_point(|v| *v <= at);
    if i == 0 {
        y[0]
    } else if i == x.len() {
        y[x.len() - 1]
    } else {
        y[i - 1] + (y[i] - y[i - 1]) * (at - x[i - 1]) / (x[i] - x[i - 1])
    }
}

/// Tables on `[0, rmax]` with `n` points (the sphere's own when `rmax` is the channel radius).
fn tables(view: &SpeciesView<'_>, projectors: &[Projector], rmax: f64, n: usize) -> Tables {
    let mut t = Tables::<f64>::new(view, projectors).unwrap();
    let p = projectors.len();
    let r: Vec<f64> = (0..n).map(|i| rmax * i as f64 / (n - 1) as f64).collect();
    let mut ae = vec![vec![0.; n]; p * p];
    let mut ps = vec![vec![0.; n]; p * p];
    for (a, pa) in projectors.iter().enumerate() {
        for (b, pb) in projectors.iter().enumerate() {
            let (ca, cb) = (&view.channels[pa.channel], &view.channels[pb.channel]);
            for k in 0..n {
                ae[a * p + b][k] = linear(view.knots, ca.ae[pa.radial], r[k])
                    * linear(view.knots, cb.ae[pb.radial], r[k]);
                ps[a * p + b][k] = linear(view.knots, ca.ps[pa.radial], r[k])
                    * linear(view.knots, cb.ps[pb.radial], r[k]);
            }
        }
    }
    let w = simpson_weights(&r).unwrap();
    let mut compensated = Vec::new();
    for l in 0..=t.lmax {
        let power = (l + 2) as i32;
        let mut pairs = Vec::new();
        for ab in 0..p * p {
            let moment: f64 = (0..n)
                .map(|k| w[k] * (ae[ab][k] - ps[ab][k]) * r[k].powi(power))
                .sum();
            pairs.push(
                (0..n)
                    .map(|k| ps[ab][k] + moment * shape_at(r[k], view.compensation_radius, l))
                    .collect::<Vec<_>>(),
            );
        }
        compensated.push(pairs);
    }
    t.r = r;
    t.ae_pair = ae;
    t.compensated = compensated;
    t
}

fn long_range(ctx: &Context, t: &Tables, points: Option<usize>) -> LongRange {
    let levels: Vec<usize> = (0..=t.lmax).collect();
    let kernels = long_range_radial_kernel(ctx, &t.r, &t.r, &levels, OMEGA, points).unwrap();
    let n = t.r.len();
    let weights: Vec<f64> = simpson_weights(&t.r)
        .unwrap()
        .into_iter()
        .zip(&t.r)
        .map(|(w, &r)| w * r * r)
        .collect();
    let contract = |kernel: &[f64], pair: &[f64]| -> Vec<f64> {
        let weighted: Vec<f64> = pair.iter().zip(&weights).map(|(v, w)| v * w).collect();
        (0..n)
            .map(|i| {
                weights[i]
                    * kernel[i * n..(i + 1) * n]
                        .iter()
                        .zip(&weighted)
                        .map(|(k, v)| k * v)
                        .sum::<f64>()
            })
            .collect()
    };
    LongRange {
        ae: kernels
            .iter()
            .map(|k| t.ae_pair.iter().map(|p| contract(k, p)).collect())
            .collect(),
        compensated: kernels
            .iter()
            .zip(&t.compensated)
            .map(|(k, pairs)| pairs.iter().map(|p| contract(k, p)).collect())
            .collect(),
    }
}

/// Exchange energy (Ha, per unit fraction) of the density matrix `d` under the pair tensor `w`.
fn energy(w: &DMatrix<f64>, d: &DMatrix<f64>) -> f64 {
    let p = d.nrows();
    let mut e = 0.;
    for i in 0..p {
        for j in 0..p {
            for k in 0..p {
                for l in 0..p {
                    e += d[(l, i)] * d[(j, k)] * w[(i * p + j, k * p + l)];
                }
            }
        }
    }
    -0.25 * e
}

/// The species `symbol` of `pbe-sr` as projector tables, with `d(qp, qs)` the reference density
/// matrix with its p and s shells scaled.
struct Atom {
    tables: SpeciesTables,
    projectors: Vec<Projector>,
}

impl Atom {
    fn new(ctx: &Context, symbol: &str) -> Self {
        let record = read(ctx, "pbe-sr", symbol);
        let tables = SpeciesTables::from_record(ctx, &record, Basis::Dual).unwrap();
        let projectors = layout(&tables.view());
        Self { tables, projectors }
    }

    fn density(&self, qp: f64, qs: f64) -> DMatrix<f64> {
        let view = self.tables.view();
        let p = self.projectors.len();
        DMatrix::from_fn(p, p, |x, y| {
            let (px, py) = (&self.projectors[x], &self.projectors[y]);
            if px.channel == py.channel && px.m == py.m {
                let f = match px.l {
                    0 => qs,
                    1 => qp,
                    _ => 1.,
                };
                f * view.channels[px.channel].reference[(px.radial, py.radial)]
            } else {
                0.
            }
        })
    }
}

/// `view` with the reference density of its channels scaled (`l = 0` by `qs`, `l = 1` by `qp`) and
/// its smooth side removed when `all_electron`: no smooth waves, no smooth core.
fn rescaled<'a>(
    view: &SpeciesView<'a>,
    references: &'a [DMatrix<f64>],
    smooth_core: &'a [f64],
    zero_waves: Option<&'a [Vec<Vec<f64>>]>,
) -> SpeciesView<'a> {
    SpeciesView {
        knots: view.knots,
        core_density: view.core_density,
        smooth_core,
        frozen_core: view.frozen_core,
        compensation_radius: view.compensation_radius,
        channels: view
            .channels
            .iter()
            .enumerate()
            .map(|(k, ch)| ChannelView {
                l: ch.l,
                radius: ch.radius,
                ae: ch.ae.clone(),
                ps: match zero_waves {
                    Some(zero) => zero[k].iter().map(Vec::as_slice).collect(),
                    None => ch.ps.clone(),
                },
                reference: &references[k],
            })
            .collect(),
    }
}

fn scaled_references(view: &SpeciesView<'_>, qp: f64, qs: f64) -> Vec<DMatrix<f64>> {
    view.channels
        .iter()
        .map(|ch| {
            let f = match ch.l {
                0 => qs,
                1 => qp,
                _ => 1.,
            };
            ch.reference * f
        })
        .collect()
}

#[test]
fn the_compensation_leaves_under_a_millielectronvolt_in_the_long_range_part_of_the_sphere_exchange()
{
    // The Coulomb part of the sphere tensor is the same inside the sphere and on the whole radial
    // range (the compensation reproduces the multipoles), and the `erf` part, the only place the
    // outside can enter through the kernel, changes the sphere's energy by under a meV.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for symbol in ["Ne", "Mg"] {
        let atom = Atom::new(&ctx, symbol);
        let view = atom.tables.view();
        let d0 = atom.density(1., 1.);
        let radius = view.channels.iter().map(|c| c.radius).fold(0., f64::max);
        let sphere = tables(&view, &atom.projectors, radius, 600);
        let full = tables(&view, &atom.projectors, 14., 700);
        let long_range_part = |t: &Tables| {
            let bare = pair_tensor(t, None).unwrap();
            let lr = long_range(&ctx, t, None);
            let sr = pair_tensor(t, Some(&lr)).unwrap();
            energy(&(&bare - &sr), &d0)
        };
        let owed = 0.25 * (long_range_part(&full) - long_range_part(&sphere)) * HA_MEV;
        assert!(
            owed.abs() < 1.,
            "{symbol}: the erf cross term of the compensation is {owed} meV"
        );
    }
}

#[test]
fn the_linearized_semilocal_terms_are_exact_to_a_few_millielectronvolts_near_the_reference_density()
{
    // The terms are first order in the density matrix about the reference atom. At the density the
    // atom reaches on a converged grid (a few tenths of a percent above the reference in the
    // spheres) and at 3 percent off in the p shell, the second-order remainder is millielectronvolts.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let a = 0.25;
    for symbol in ["Ne", "Mg"] {
        let atom = Atom::new(&ctx, symbol);
        let view = atom.tables.view();
        let base = screened_hybrid(&ctx, &view, &atom.projectors, OMEGA, a).unwrap();
        let dot = |m: &DMatrix<f64>, d: &DMatrix<f64>| m.component_mul(d).sum();
        for (qp, qs, gate) in [(1., 1., 1e-6), (1.006, 1.006, 1.), (0.97, 1., 3.)] {
            let references = scaled_references(&view, qp, qs);
            let moved = rescaled(&view, &references, view.smooth_core, None);
            let exact = screened_hybrid(&ctx, &moved, &atom.projectors, OMEGA, a).unwrap();
            let d = atom.density(qp, qs);
            let error = -a
                * ((exact.constant + dot(&exact.v, &d)) - (base.constant + dot(&base.v, &d)))
                * HA_MEV;
            assert!(
                error.abs() < gate,
                "{symbol} (p {qp}, s {qs}): linearization error {error} meV"
            );
        }
    }
}

#[test]
fn the_terms_at_the_reference_density_give_the_all_electron_hse06_minus_pbe_of_the_valence() {
    // Valence only, exact radial kernels, no grid: Ne and Mg against the all-electron differences of
    // the same density measured with an independent Gaussian-basis code (463.5 and 330.5 meV; the
    // reference atom of the dataset is scalar relativistic and its own, hence the 22 meV on Ne).
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let a = 0.25;
    for (symbol, target, window) in [("Ne", 463.5, 30.), ("Mg", 330.5, 5.)] {
        let atom = Atom::new(&ctx, symbol);
        let view = atom.tables.view();
        let mut full = tables(&view, &atom.projectors, 14., 700);
        for level in full.compensated.iter_mut() {
            for pair in level.iter_mut() {
                pair.iter_mut().for_each(|v| *v = 0.);
            }
        }
        let lr = long_range(&ctx, &full, None);
        let w_ae = pair_tensor(&full, Some(&lr)).unwrap();
        let zero_core = vec![0.; view.knots.len()];
        let zero_waves: Vec<Vec<Vec<f64>>> = view
            .channels
            .iter()
            .map(|ch| ch.ps.iter().map(|_| vec![0.; view.knots.len()]).collect())
            .collect();
        let references = scaled_references(&view, 1., 1.);
        let all_electron = rescaled(&view, &references, &zero_core, Some(&zero_waves));
        let side = screened_hybrid(&ctx, &all_electron, &atom.projectors, OMEGA, a).unwrap();
        let d0 = atom.density(1., 1.);
        let semilocal = -a * (side.constant + side.v.component_mul(&d0).sum());
        let valence = (a * energy(&w_ae, &d0) + semilocal) * HA_MEV;
        assert!(
            (valence - target).abs() < window,
            "{symbol}: the valence HSE06 - PBE of the reference density is {valence} meV, all-electron {target}"
        );
    }
}

/// The valence HSE06 - PBE (meV) of the all-electron radial model (exact kernels, no grid) of the
/// reference density with the radial coordinate of every p partial wave scaled by `s` (the norm
/// stays one: `phi(r) -> s^(3/2) phi(s r)`), and the fraction of the p charge inside the sphere.
fn compacted_p_shell(ctx: &Context, atom: &Atom, s: f64) -> (f64, f64) {
    let a = 0.25;
    let view = atom.tables.view();
    let knots = view.knots;
    let waves: Vec<Vec<Vec<f64>>> = view
        .channels
        .iter()
        .map(|ch| {
            ch.ae
                .iter()
                .map(|w| {
                    if ch.l == 1 {
                        knots
                            .iter()
                            .map(|&r| s.powf(1.5) * linear(knots, w, s * r))
                            .collect()
                    } else {
                        w.to_vec()
                    }
                })
                .collect()
        })
        .collect();
    let references: Vec<DMatrix<f64>> = view.channels.iter().map(|c| c.reference.clone()).collect();
    let moved = SpeciesView {
        knots,
        core_density: view.core_density,
        smooth_core: view.smooth_core,
        frozen_core: view.frozen_core,
        compensation_radius: view.compensation_radius,
        channels: view
            .channels
            .iter()
            .enumerate()
            .map(|(k, ch)| ChannelView {
                l: ch.l,
                radius: ch.radius,
                ae: waves[k].iter().map(Vec::as_slice).collect(),
                ps: ch.ps.clone(),
                reference: &references[k],
            })
            .collect(),
    };
    let mut full = tables(&moved, &atom.projectors, 14., 700);
    for level in full.compensated.iter_mut() {
        for pair in level.iter_mut() {
            pair.iter_mut().for_each(|v| *v = 0.);
        }
    }
    let lr = long_range(ctx, &full, None);
    let w_ae = pair_tensor(&full, Some(&lr)).unwrap();
    let zero_core = vec![0.; knots.len()];
    let zero_waves: Vec<Vec<Vec<f64>>> = view
        .channels
        .iter()
        .map(|ch| ch.ps.iter().map(|_| vec![0.; knots.len()]).collect())
        .collect();
    let all_electron = rescaled(&moved, &references, &zero_core, Some(&zero_waves));
    let side = screened_hybrid(ctx, &all_electron, &atom.projectors, OMEGA, a).unwrap();
    let d0 = atom.density(1., 1.);
    let semilocal = -a * (side.constant + side.v.component_mul(&d0).sum());
    let energy_mev = (a * energy(&w_ae, &d0) + semilocal) * HA_MEV;
    // the p charge inside the sphere of the p channel
    let mut inside = 0.;
    for ch in view.channels.iter().enumerate().filter(|(_, c)| c.l == 1) {
        let (k, c) = ch;
        let r: Vec<f64> = knots.iter().copied().filter(|&r| r <= c.radius).collect();
        let w = simpson_weights(&r).unwrap();
        for i in 0..c.ae.len() {
            for j in 0..c.ae.len() {
                let q: f64 = (0..r.len())
                    .map(|n| w[n] * waves[k][i][n] * waves[k][j][n] * r[n] * r[n])
                    .sum();
                inside += references[k][(i, j)] * q;
            }
        }
    }
    (energy_mev, inside)
}

#[test]
fn a_more_compact_p_shell_with_the_same_norm_raises_hse06_minus_pbe_by_a_few_millielectronvolts() {
    // The PAW atom on a converged grid holds about 0.6 % more charge of the p shell inside the
    // sphere than its reference atom, and its HSE06 - PBE sits below the all-electron value. The
    // radial model says the first cannot be the cause of the second: moving the same p charge
    // inward (norm kept) by 0.5 % raises HSE06 - PBE of Ne by about 6 meV, it does not lower it.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let atom = Atom::new(&ctx, "Ne");
    let (e0, q0) = compacted_p_shell(&ctx, &atom, 1.);
    let (e, q) = compacted_p_shell(&ctx, &atom, 1.01);
    let (more, shift) = (100. * (q / q0 - 1.), e - e0);
    assert!(
        (0.3..0.8).contains(&more),
        "the p charge in the sphere moved by {more} %"
    );
    assert!(
        (2. ..15.).contains(&shift),
        "HSE06 - PBE moved by {shift} meV"
    );
}
