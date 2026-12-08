//! The pointwise gates of the noncollinear gradient reduction layer.
use mandacaru_models::{
    noncollinear_gga::directional, noncollinear_gga::directional_replayed,
    noncollinear_gga::evaluate, noncollinear_gga::evaluate_with, noncollinear_gga::record,
    noncollinear_gga::second_change, noncollinear_gga::CollinearPoint, noncollinear_gga::Fields,
    noncollinear_gga::Partials, noncollinear_gga::Regime, noncollinear_gga::Semilocal,
    noncollinear_gga::FLOOR, noncollinear_gga::ORIGIN, noncollinear_gga::SERIES_BELOW,
    noncollinear_gga::WEIGHT_CUTOFF,
};
use std::collections::BTreeMap;
use std::ops::{Add, Mul, Sub};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
    fn log_between(&mut self, lo: f64, hi: f64) -> f64 {
        (lo.ln() + (hi.ln() - lo.ln()) * self.uniform()).exp()
    }
    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2. * u.ln()).sqrt() * (2. * std::f64::consts::PI * v).cos()
    }
    fn unit(&mut self) -> [f64; 3] {
        loop {
            let v = [self.normal(), self.normal(), self.normal()];
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if r > 1e-3 {
                return [v[0] / r, v[1] / r, v[2] / r];
            }
        }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `mu / n`, and `2 omega / (g + C)`.
fn scales(f: &Fields) -> (f64, f64) {
    let mu = dot(f.m, f.m).sqrt();
    let g = dot(f.grad_n, f.grad_n);
    let c: f64 = f.grad_m.iter().map(|r| dot(*r, *r)).sum();
    let w: [f64; 3] = std::array::from_fn(|a| (0..3).map(|i| f.grad_n[i] * f.grad_m[i][a]).sum());
    let omega = dot(w, w).sqrt();
    (
        if f.n > 0. { mu / f.n } else { 0. },
        if g + c > 0. { 2. * omega / (g + c) } else { 0. },
    )
}

#[derive(Clone, Copy)]
enum Mu {
    Zero,
    Log(f64, f64),
    Lin(f64, f64),
}
#[derive(Clone, Copy)]
enum Omega {
    /// Gradients of `m` drawn freely.
    Free,
    /// `w = 0` through `grad m` orthogonal to `grad n`.
    Perp,
    /// `grad m = 0`.
    NoGradM,
    /// `grad n = 0`.
    NoGradN,
    /// `grad m` orthogonal to `grad n` plus a part along it of relative size `eps`.
    Small(f64, f64),
    /// Everything zero.
    NoGradients,
    /// Every gradient (`grad n` and `grad m`, free directions) a factor in `(lo, hi)` of its
    /// natural size `n^(4/3)`: the round-off gradients of a symmetry point (the bond midpoint of a
    /// molecule), where the ratio `omega~` of the contractions is of order one and says nothing
    /// (the mixture quotient `(h_+ - h_-) / (2 mu omega)` had no digits there).
    Weak(f64, f64),
}

fn noncollinear(rng: &mut Rng, mu: Mu, om: Omega, density: (f64, f64)) -> Fields {
    let n = rng.log_between(density.0, density.1);
    let mu_t = match mu {
        Mu::Zero => 0.,
        Mu::Log(lo, hi) => rng.log_between(lo, hi),
        Mu::Lin(lo, hi) => rng.between(lo, hi),
    };
    let dir = rng.unit();
    let m = [mu_t * n * dir[0], mu_t * n * dir[1], mu_t * n * dir[2]];
    let gscale = n.powf(4. / 3.);
    let ghat = rng.unit();
    let mut grad_n = {
        let a = rng.log_between(0.05, 5.);
        [
            a * gscale * ghat[0],
            a * gscale * ghat[1],
            a * gscale * ghat[2],
        ]
    };
    let mut rows: [[f64; 3]; 3] = [[0.; 3]; 3]; // rows[a][i] = d_i m_a
    for row in &mut rows {
        let b = rng.log_between(0.05, 3.) * gscale;
        let r = rng.unit();
        *row = [b * r[0], b * r[1], b * r[2]];
    }
    let gn_norm = dot(grad_n, grad_n).sqrt();
    let along = [
        grad_n[0] / gn_norm,
        grad_n[1] / gn_norm,
        grad_n[2] / gn_norm,
    ];
    let project = |row: &mut [f64; 3], keep: f64| {
        let p = dot(*row, along);
        for i in 0..3 {
            row[i] += (keep - 1.) * p * along[i];
        }
    };
    match om {
        Omega::Free => {}
        Omega::Perp => rows.iter_mut().for_each(|r| project(r, 0.)),
        Omega::NoGradM => rows = [[0.; 3]; 3],
        Omega::NoGradN => grad_n = [0.; 3],
        Omega::Small(lo, hi) => {
            let eps = rng.log_between(lo, hi);
            for row in &mut rows {
                let p = dot(*row, along);
                let norm = dot(*row, *row).sqrt();
                let sign = if rng.uniform() < 0.5 { -1. } else { 1. };
                for i in 0..3 {
                    row[i] += (sign * eps * norm - p) * along[i];
                }
            }
        }
        Omega::NoGradients => {
            grad_n = [0.; 3];
            rows = [[0.; 3]; 3];
        }
        Omega::Weak(lo, hi) => {
            let factor = rng.log_between(lo, hi);
            grad_n = grad_n.map(|x| x * factor);
            for row in &mut rows {
                *row = row.map(|x| x * factor);
            }
        }
    }
    // grad_m[i][a]
    let grad_m = std::array::from_fn(|i| std::array::from_fn(|a| rows[a][i]));
    Fields {
        n,
        m,
        grad_n,
        grad_m,
    }
}

fn point(name: &str, relativistic: bool) -> Semilocal {
    Semilocal::new(name, relativistic).unwrap()
}

fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
}

/// `work(index)` for `0..count` on scoped threads; results in index order.
fn run<R: Send>(count: usize, work: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let t = threads().max(1);
    let mut chunks: Vec<Vec<(usize, R)>> = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..t)
            .map(|id| {
                let work = &work;
                s.spawn(move || {
                    (id..count)
                        .step_by(t)
                        .map(|i| (i, work(i)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            chunks.push(h.join().unwrap());
        }
    });
    let mut all: Vec<(usize, R)> = chunks.into_iter().flatten().collect();
    all.sort_by_key(|p| p.0);
    all.into_iter().map(|p| p.1).collect()
}

fn decade(x: f64) -> i32 {
    if x <= 0. {
        -99
    } else {
        x.log10().floor() as i32
    }
}

/// The largest error per class, per decade of `mu / n` and per decade of omega tilde.
#[derive(Default)]
struct Bins {
    all: f64,
    skipped: usize,
    /// Points on the local-density correlation's kink ([`on_correlation_kink`]), not differenced:
    /// a function of where the density draw falls, not a stencil that failed to be smooth. They
    /// are not in `total`, so they never widen the denominator of the `skipped` cap.
    kinked: usize,
    /// The points that were differenced (smooth or not), the kinked ones excluded.
    total: usize,
    mu: BTreeMap<i32, f64>,
    om: BTreeMap<i32, f64>,
    worst: Option<(f64, Fields)>,
}
impl Bins {
    fn exclude_kink(&mut self) {
        self.kinked += 1;
    }
    fn add(&mut self, fields: &Fields, err: Option<f64>) {
        self.total += 1;
        let Some(err) = err else {
            self.skipped += 1;
            return;
        };
        let (mu_t, om_t) = scales(fields);
        let slot = self.mu.entry(decade(mu_t)).or_insert(0.);
        *slot = slot.max(err);
        let slot = self.om.entry(decade(om_t)).or_insert(0.);
        *slot = slot.max(err);
        if err > self.all {
            self.all = err;
            self.worst = Some((err, *fields));
        }
    }
    fn report(&self, label: &str) {
        println!(
            "{label}: max {:.3e}, {} points differenced, {} skipped (stencil not smooth), {} more on the correlation kink (not differenced)",
            self.all, self.total, self.skipped, self.kinked
        );
        let fmt = |m: &BTreeMap<i32, f64>| {
            m.iter()
                .map(|(k, v)| format!("1e{k}:{v:.1e}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        println!("  by decade of mu/n:      {}", fmt(&self.mu));
        println!("  by decade of omega~:    {}", fmt(&self.om));
        if let Some((e, f)) = &self.worst {
            println!("  worst {e:.3e} at {f:?}");
        }
    }
}

/// `(P(x + h d) - P(x - h d)) / 2h` of `eval`, Richardson to sixth order; `None` if the
/// stencil is not smooth (the caller skips a point whose two fourth-order estimates, returned
/// as the gap, differ by more than three times the gate; a kink,
/// such as the second derivative's jump of the local-density correlation at `r_s = 1`, or a
/// failed evaluation, is skipped and counted).
fn derivative(
    eval: &dyn Fn(&[f64; 16]) -> Option<[f64; 17]>,
    x: &[f64; 16],
    dir: &[f64; 16],
    h: f64,
) -> Option<([f64; 17], [f64; 17])> {
    let central = |step: f64| -> Option<[f64; 17]> {
        let plus: [f64; 16] = std::array::from_fn(|k| x[k] + step * dir[k]);
        let minus: [f64; 16] = std::array::from_fn(|k| x[k] - step * dir[k]);
        let (p, m) = (eval(&plus)?, eval(&minus)?);
        Some(std::array::from_fn(|k| (p[k] - m[k]) / (2. * step)))
    };
    // four nested steps: three fourth-order estimates, two sixth-order ones; a kink inside the
    // outer stencils only shows if it moves the estimates apart
    let (d1, d2, d4, d8) = (
        central(h)?,
        central(h / 2.)?,
        central(h / 4.)?,
        central(h / 8.)?,
    );
    let r1: [f64; 17] = std::array::from_fn(|k| (4. * d2[k] - d1[k]) / 3.);
    let r2: [f64; 17] = std::array::from_fn(|k| (4. * d4[k] - d2[k]) / 3.);
    let r3: [f64; 17] = std::array::from_fn(|k| (4. * d8[k] - d4[k]) / 3.);
    let s1: [f64; 17] = std::array::from_fn(|k| (16. * r2[k] - r1[k]) / 15.);
    let s2: [f64; 17] = std::array::from_fn(|k| (16. * r3[k] - r2[k]) / 15.);
    let gap = std::array::from_fn(|k| {
        (r2[k] - r1[k])
            .abs()
            .max((r3[k] - r2[k]).abs())
            .max((s2[k] - s1[k]).abs())
    });
    Some((s2, gap))
}

fn energy_and_partials(point: &Semilocal, x: &[f64; 16]) -> Option<[f64; 17]> {
    let p = evaluate(point, &Fields::from_array(*x)).ok()?;
    let mut out = [0.; 17];
    out[0] = p.energy;
    out[1..].copy_from_slice(&p.to_array());
    Some(out)
}

/// The natural scales of the potentials and of the fluxes at `x`: the largest entry of the group,
/// not below `f / n` and `f / |grad|`.
fn group_scales(x: &[f64; 16], energy: f64, partials: &[f64; 16]) -> (f64, f64) {
    let f = Fields::from_array(*x);
    let gnorm = (dot(f.grad_n, f.grad_n) + f.grad_m.iter().map(|r| dot(*r, *r)).sum::<f64>())
        .sqrt()
        .max(1e-2 * f.n.powf(4. / 3.));
    let v = partials[..4].iter().fold(0., |a: f64, b| a.max(b.abs()));
    let p = partials[4..].iter().fold(0., |a: f64, b| a.max(b.abs()));
    (
        v.max(energy.abs() / f.n.max(1e-300)),
        p.max(if gnorm > 0. { energy.abs() / gnorm } else { 0. }),
    )
}

const RHO: f64 = 0.005;
/// What a finite-difference stencil came to.
#[derive(Clone, Copy)]
enum Stencil {
    /// Its estimate and the analytic value differ by this much (in the gate's units), whatever its gap.
    Agrees(f64),
    /// It misses its gate by this much and its own Richardson gap says the function is not smooth
    /// across it.
    Dropped(f64),
}
/// The gate of the energy's central differences against the partials, and of the partials' central
/// differences against the directional derivative. A stencil is dropped (and counted) only where it
/// misses its gate and its own Richardson gap says the function is not smooth across it: one that
/// agrees is a pass whatever its gap.
const GATE_PARTIALS: f64 = 1e-8;
const GATE_DIRECTIONAL: f64 = 1e-7;
/// The round-off floor of the energy's central differences, in units of `|f|`: the energy's
/// own relative noise over the smallest step (the hybrid's hole model evaluates with a relative
/// noise about thirty times the local functionals').
fn fd_noise(name: &str) -> f64 {
    if name == "hse06" {
        1e-10
    } else {
        3e-12
    }
}

/// The range the density `n` of every generated state is drawn from, log-uniformly
/// (`Rng::log_between` in `noncollinear`).
const DENSITY_RANGE: (f64, f64) = (1e-4, 20.);

/// The density of the local-density correlation's branch switch, `r_s = 1`: `n = 3 / (4 pi)`.
const KINK_DENSITY: f64 = 0.75 / std::f64::consts::PI;

/// A point is on the kink when its density is within this fraction of [`KINK_DENSITY`].
const KINK_WINDOW: f64 = 0.02;

/// The share of a log-uniform draw over [`DENSITY_RANGE`] that falls in the window of the kink:
/// `ln((1 + w) / (1 - w)) / ln(hi / lo)`, 0.33 percent for the present constants.
fn kink_share() -> f64 {
    ((1. + KINK_WINDOW) / (1. - KINK_WINDOW)).ln() / (DENSITY_RANGE.1 / DENSITY_RANGE.0).ln()
}

/// The most points of `drawn` that may sit on the kink: the mean `kink_share() * drawn` plus five
/// standard deviations and one (a Poisson tail below 1e-6). 0.4 of the 126 points of a
/// componentwise class (the cap is then 4), 17 of the 5263 of a random-direction one. The seeds
/// are fixed; a larger count means the window or the draw changed. Applied to each class and to
/// the points of all the classes of a test together: a defect that doubled the density near the
/// kink would be inside one class's scatter and outside the pooled one.
fn max_kinked(drawn: usize) -> usize {
    let mean = kink_share() * drawn as f64;
    (mean + 5. * mean.sqrt() + 1.) as usize
}

/// The local-density correlation switches branch at `r_s = 1`, `n = 3 / (4 pi)`, where its second
/// derivative jumps: a central difference of a first derivative across it is not a derivative of
/// a smooth function. Points within [`KINK_WINDOW`] of it are not differenced; they are counted
/// apart from the stencils that were not smooth (`Bins::kinked`), since how many a class draws is
/// a matter of where its densities fall (three of 126 in the weak-gradient class
/// `mu/n 1e-6..1e-2`, all at `n` near 0.2387).
fn on_correlation_kink(name: &str, f: &Fields) -> bool {
    name == "lda" && (f.n / KINK_DENSITY - 1.).abs() < KINK_WINDOW
}

/// Step scale of each of the 16 fields.
fn steps(f: &Fields) -> [f64; 16] {
    let (mu_t, _) = scales(f);
    let sn = f.n * (1. - mu_t).max(1e-3);
    let gnorm =
        (dot(f.grad_n, f.grad_n) + f.grad_m.iter().map(|r| dot(*r, *r)).sum::<f64>()).sqrt();
    std::array::from_fn(|k| {
        RHO * if k < 4 {
            sn
        } else {
            gnorm.max(1e-2 * f.n.powf(4. / 3.))
        }
    })
}

/// Error of the 16 partials against central differences of the energy, relative to the group scale.
fn partials_error(point: &Semilocal, f: &Fields) -> Option<Stencil> {
    let x = f.to_array();
    let p = evaluate(point, f).ok()?;
    let partials = p.to_array();
    let (sv, sp) = group_scales(&x, p.energy, &partials);
    let h = steps(f);
    let eval = |y: &[f64; 16]| energy_and_partials(point, y);
    let mut worst = 0.0f64;
    for k in 0..16 {
        let mut dir = [0.; 16];
        dir[k] = 1.;
        let (best, gap) = derivative(&eval, &x, &dir, h[k])?;
        let scale = if k < 4 { sv } else { sp };
        let miss = (best[0] - partials[k]).abs() / scale;
        if miss >= GATE_PARTIALS && gap[0] > 3e-8 * scale {
            return Some(Stencil::Dropped(miss));
        }
        worst = worst.max(miss);
    }
    Some(Stencil::Agrees(worst))
}

/// Error of the 16 partials against a central difference of the energy along one random
/// direction: `|FD - sum_k P_k d_k|` in units of `sum_k |P_k d_k|`.
fn partials_direction_error(
    point: &Semilocal,
    f: &Fields,
    rng: &mut Rng,
    noise: f64,
) -> Option<Stencil> {
    let x = f.to_array();
    let h = steps(f);
    let dir: [f64; 16] = std::array::from_fn(|k| rng.normal() * h[k] / RHO);
    let p = evaluate(point, f).ok()?;
    let partials = p.to_array();
    let eval = |y: &[f64; 16]| energy_and_partials(point, y);
    let (best, gap) = derivative(&eval, &x, &dir, RHO)?;
    let analytic: f64 = (0..16).map(|k| partials[k] * dir[k]).sum();
    let size: f64 = (0..16).map(|k| (partials[k] * dir[k]).abs()).sum();
    // a central difference of the energy cannot resolve a slope below its own round-off, about
    // `noise |f|`: a direction whose slope is smaller than that is judged against the noise floor
    // scaled to the gate (`noise |f| / 1e-8`), not against its own size
    let miss = (best[0] - analytic).abs() / size.max(noise * p.energy.abs() * 1e8);
    if miss >= GATE_PARTIALS && gap[0] > 3e-8 * size + noise * p.energy.abs() {
        return Some(Stencil::Dropped(miss));
    }
    Some(Stencil::Agrees(miss))
}

/// Error of the directional derivative of the partials against central differences of the
/// partials along one random direction, relative to the group scale.
fn directional_error(point: &Semilocal, f: &Fields, rng: &mut Rng) -> Option<Stencil> {
    let x = f.to_array();
    let h = steps(f);
    let dir: [f64; 16] = std::array::from_fn(|k| rng.normal() * h[k] / RHO);
    let (value, tangent) = directional(point, f, &Fields::from_array(dir)).ok()?;
    let partials = value.to_array();
    let (sv, sp) = group_scales(&x, value.energy, &partials);
    let eval = |y: &[f64; 16]| energy_and_partials(point, y);
    // the direction already carries the step scales; h is its overall size
    let (best, gap) = derivative(&eval, &x, &dir, RHO)?;
    let tangent_array = tangent.to_array();
    let mut worst = 0.0f64;
    for k in 0..16 {
        let scale = if k < 4 { sv } else { sp };
        let miss = (best[1 + k] - tangent_array[k]).abs() / scale;
        if miss >= GATE_DIRECTIONAL && gap[1 + k] > 3e-7 * scale {
            return Some(Stencil::Dropped(miss));
        }
        worst = worst.max(miss);
    }
    Some(Stencil::Agrees(worst))
}

struct Class {
    name: &'static str,
    mu: Mu,
    om: Omega,
}

fn classes() -> Vec<Class> {
    vec![
        Class {
            name: "generic, mu/n 0.01..0.9",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Free,
        },
        Class {
            name: "polarized, mu/n 0.9..0.99",
            mu: Mu::Lin(0.9, 0.99),
            om: Omega::Free,
        },
        Class {
            name: "mu/n 1e-12..1e-3",
            mu: Mu::Log(1e-12, 1e-3),
            om: Omega::Free,
        },
        Class {
            name: "omega~ 1e-12..1e-3",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Small(1e-12, 1e-3),
        },
        Class {
            name: "both small",
            mu: Mu::Log(1e-12, 1e-3),
            om: Omega::Small(1e-12, 1e-3),
        },
        Class {
            name: "m = 0, grad m free",
            mu: Mu::Zero,
            om: Omega::Free,
        },
        Class {
            name: "m = 0, grad m = 0",
            mu: Mu::Zero,
            om: Omega::NoGradM,
        },
        Class {
            name: "m free, w = 0 (grad m perpendicular)",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Perp,
        },
        Class {
            name: "m free, grad m = 0",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::NoGradM,
        },
        Class {
            name: "m free, grad n = 0",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::NoGradN,
        },
        Class {
            name: "m = 0, grad n = 0",
            mu: Mu::Zero,
            om: Omega::NoGradN,
        },
        Class {
            name: "everything zero but n",
            mu: Mu::Zero,
            om: Omega::NoGradients,
        },
        Class {
            name: "mu/n at the series switch",
            mu: Mu::Log(5e-4, 2e-3),
            om: Omega::Free,
        },
        Class {
            name: "omega~ at the series switch",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Small(2e-4, 2e-3),
        },
        Class {
            name: "mu/n at the floor",
            mu: Mu::Log(5e-9, 1e-7),
            om: Omega::Free,
        },
        Class {
            name: "omega~ at the floor",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Small(5e-9, 1e-7),
        },
        // the gradients of a symmetry point, with omega~ of order one
        Class {
            name: "weak gradients 1e-30..1e-14 of n^(4/3), mu/n 0.01..0.9",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Weak(1e-30, 1e-14),
        },
        Class {
            name: "weak gradients 1e-14..1e-6 of n^(4/3), mu/n 0.01..0.9",
            mu: Mu::Lin(0.01, 0.9),
            om: Omega::Weak(1e-14, 1e-6),
        },
        Class {
            name: "weak gradients 1e-14..1e-6 of n^(4/3), mu/n 1e-6..1e-2",
            mu: Mu::Log(1e-6, 1e-2),
            om: Omega::Weak(1e-14, 1e-6),
        },
    ]
}

const TOTAL: usize = 100_000;

/// How a finite-difference gate differences the energy or the partials.
#[derive(Clone, Copy, PartialEq)]
enum Fd {
    /// The energy against the 16 partials along one random direction.
    EnergyAlong,
    /// The energy against each partial along its own axis.
    EnergyAlongAxes,
    /// The partials against the directional derivative along one random direction.
    PartialsAlong,
}

/// The branch argument vector `(n_+, n_-, s_uu, s_ud, s_dd)` of the branch `sign` at `f` (the
/// layer's definition, written with the cancelling differences: only a diagnostic).
fn branch_args(f: &Fields, sign: f64) -> [f64; 5] {
    let mu = dot(f.m, f.m).sqrt();
    let g = dot(f.grad_n, f.grad_n);
    let c: f64 = f.grad_m.iter().map(|r| dot(*r, *r)).sum();
    let w: [f64; 3] = std::array::from_fn(|a| (0..3).map(|i| f.grad_n[i] * f.grad_m[i][a]).sum());
    let omega = dot(w, w).sqrt();
    let half = (g + c) / 4.;
    [
        ((f.n + mu) / 2.).max(0.),
        ((f.n - mu) / 2.).max(0.),
        half + sign * omega / 2.,
        (g - c) / 4.,
        half - sign * omega / 2.,
    ]
}

/// The point function along the line through `x` in the direction `dir`, on branch `sign`:
/// `[f, f_1..f_5, args_1..args_5]` and its Richardson derivative and gap.
fn branch_curve(
    point: &Semilocal,
    x: &[f64; 16],
    dir: &[f64; 16],
    sign: f64,
) -> Option<([f64; 17], [f64; 17])> {
    let eval = |y: &[f64; 16]| -> Option<[f64; 17]> {
        let a = branch_args(&Fields::from_array(*y), sign);
        let (e, p) = point.partials(a).ok()?;
        let mut out = [0.; 17];
        out[0] = e;
        out[1..6].copy_from_slice(&p);
        out[6..11].copy_from_slice(&a);
        Some(out)
    };
    derivative(&eval, x, dir, RHO)
}

/// Whether the engine's own point function explains a miss of the layer's finite differences along
/// `dir`: on one of the two branch curves of the same line it misses its own partials (`order` 0,
/// the energy against its gradient) or its own Hessian applied to the direction (`order` 1, the
/// partials) by a tenth of what the layer missed, or its stencil is not smooth, in the units the
/// layer's gate uses. `layer_error` is that miss (the gate where the layer's stencil was dropped).
/// The layer's energy density is `sum_b p_b f(args_b)` with smooth weights, so a kink of the
/// engine's function along the line is a kink of the layer's.
fn point_function_explains(
    point: &Semilocal,
    f: &Fields,
    dir: &[f64; 16],
    order: usize,
    layer_error: f64,
) -> bool {
    let x = f.to_array();
    let Ok(layer) = evaluate(point, f) else {
        return false;
    };
    let layer_size: f64 = (0..16).map(|k| (layer.to_array()[k] * dir[k]).abs()).sum();
    let share = 0.1 * layer_error;
    for sign in [1., -1.] {
        let Some((best, gap)) = branch_curve(point, &x, dir, sign) else {
            return true;
        };
        let a = branch_args(f, sign);
        let Ok((_, p, hessian)) = point.hessian(a) else {
            return true;
        };
        let along: [f64; 5] = std::array::from_fn(|k| best[6 + k]);
        if order == 0 {
            let analytic: f64 = (0..5).map(|k| p[k] * along[k]).sum();
            if gap[0] > 3e-8 * layer_size || (best[0] - analytic).abs() > share * layer_size {
                return true;
            }
        } else {
            let tangent: [f64; 5] =
                std::array::from_fn(|k| (0..5).map(|j| hessian[k][j] * along[j]).sum());
            let scale = p.iter().fold(0., |s: f64, v| s.max(v.abs()));
            for k in 0..5 {
                if gap[1 + k] > 3e-7 * scale || (best[1 + k] - tangent[k]).abs() > share * scale {
                    return true;
                }
            }
        }
    }
    false
}

/// The directions a finite-difference gate used at `f`, redrawn from the generator state `probe`
/// it started from.
fn gate_directions(fd: Fd, f: &Fields, mut probe: Rng) -> Vec<[f64; 16]> {
    let h = steps(f);
    match fd {
        Fd::EnergyAlongAxes => (0..16)
            .map(|k| std::array::from_fn(|q| if q == k { h[k] / RHO } else { 0. }))
            .collect(),
        _ => vec![std::array::from_fn(|k| probe.normal() * h[k] / RHO)],
    }
}

/// `measure` on `total` random noncollinear points spread over the classes; the largest error
/// per class and per decade is printed, and every class must stay below `tolerance`.
///
/// A stencil that misses its gate (its own gap saying the function is not smooth across it, or not)
/// counts as a failure, except for the hybrid, whose own point function has a slope kink where a spin
/// channel's reduced gradient crosses one: there it is accepted only where the engine's point
/// function, on one of the two branch curves of the same line, shows a miss a tenth of the layer's
/// or a kink of its own. Every such point is counted by kind (dropped by the gap, above the gate with a
/// smooth gap) with the largest miss, per class and in total; any point it does not explain fails.
/// The semilocal functionals keep the plain 2 percent cap on dropped stencils; the points of the
/// local-density correlation's kink are counted apart (outside that cap's denominator), with their
/// own cap per class ([`max_kinked`]).
fn gate<F: Fn(&Semilocal, &Fields, &mut Rng) -> Option<Stencil> + Sync>(
    label: &str,
    name: &str,
    relativistic: bool,
    fd: Fd,
    total: usize,
    tolerance: f64,
    measure: F,
) {
    let hybrid = name == "hse06";
    let order = usize::from(fd == Fd::PartialsAlong);
    let p = point(name, relativistic);
    let all = classes();
    let per_class = total / all.len();
    let mut overall = 0.0f64;
    let (mut passed, mut dropped_total, mut above_total, mut points) =
        (0usize, 0usize, 0usize, 0usize);
    let mut worst_attributed = 0.0f64;
    let (mut pooled_kinked, mut pooled_drawn) = (0usize, 0usize);
    for (ci, class) in all.iter().enumerate() {
        let dropped = AtomicUsize::new(0);
        let above = AtomicUsize::new(0);
        let results = run(per_class, |i| {
            let mut rng = Rng(0xA5A5_0000 + (ci as u64) * 1_000_003 + i as u64);
            let f = noncollinear(&mut rng, class.mu, class.om, DENSITY_RANGE);
            if on_correlation_kink(name, &f) {
                return (f, None, 0.);
            }
            let probe = Rng(rng.0);
            let stencil = measure(&p, &f, &mut rng);
            let (outcome, attributed) = match stencil {
                None => (None, 0.),
                Some(Stencil::Agrees(e)) if e < tolerance => (Some(e), 0.),
                Some(kind) => {
                    let (miss, was_dropped) = match kind {
                        Stencil::Agrees(e) => (e, false),
                        Stencil::Dropped(e) => (e, true),
                    };
                    let explained = hybrid
                        && gate_directions(fd, &f, probe)
                            .iter()
                            .any(|d| point_function_explains(&p, &f, d, order, miss.min(1.)));
                    if explained {
                        let counter = if was_dropped { &dropped } else { &above };
                        counter.fetch_add(1, Ordering::Relaxed);
                        (None, miss)
                    } else if was_dropped {
                        (if hybrid { Some(f64::INFINITY) } else { None }, 0.)
                    } else {
                        (Some(miss), 0.)
                    }
                }
            };
            (f, outcome, attributed)
        });
        let mut bins = Bins::default();
        for (f, e, _) in &results {
            if on_correlation_kink(name, f) {
                bins.exclude_kink();
            } else {
                bins.add(f, *e);
            }
        }
        bins.report(&format!("{label} [{name}] {}", class.name));
        let (dropped, above) = (
            dropped.load(Ordering::Relaxed),
            above.load(Ordering::Relaxed),
        );
        let class_worst = results.iter().map(|r| r.2).fold(0., f64::max);
        if hybrid {
            println!(
                "  {dropped} dropped by the gap and {above} above the gate with a smooth gap, all explained by the engine point function's own branch curves (largest miss {class_worst:.2e})"
            );
        }
        passed += results.iter().filter(|r| r.1.is_some()).count();
        (dropped_total, above_total, points) = (
            dropped_total + dropped,
            above_total + above,
            points + bins.total,
        );
        worst_attributed = worst_attributed.max(class_worst);
        overall = overall.max(bins.all);
        assert!(
            hybrid || bins.skipped * 50 <= bins.total,
            "{label} [{name}] {}: {} of {} stencils were not smooth",
            class.name,
            bins.skipped,
            bins.total
        );
        // the kink exclusion is a window of 2 percent of the density on each side of one value:
        // the draw's own scatter, never the bulk of a class (see `max_kinked`)
        let cap = max_kinked(bins.total + bins.kinked);
        assert!(
            bins.kinked <= cap,
            "{label} [{name}] {}: {} points sit on the correlation kink (at most {cap})",
            class.name,
            bins.kinked
        );
        pooled_kinked += bins.kinked;
        pooled_drawn += bins.total + bins.kinked;
        assert!(
            bins.all < tolerance,
            "{label} [{name}] {}: {:.3e} >= {tolerance:.0e}",
            class.name,
            bins.all
        );
    }
    // The classes together: each is inside its own scatter, a defect that raised the density of
    // the draw near the kink in all of them is not inside the pooled one.
    assert!(
        pooled_kinked <= max_kinked(pooled_drawn),
        "{label} [{name}]: {pooled_kinked} of {pooled_drawn} points sit on the correlation kink \
         (at most {})",
        max_kinked(pooled_drawn)
    );
    if hybrid {
        println!(
            "{label} [{name}] in total: {passed} of {points} stencils agree within the gate, {dropped_total} dropped by the gap and {above_total} above the gate with a smooth gap (all explained by the engine's own function), largest explained miss {worst_attributed:.2e}"
        );
    }
    println!("{label} [{name}] worst over all classes {overall:.3e} (gate {tolerance:.0e})");
}

// ---- collinear states ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Collinear {
    fields: Fields,
    axis: [f64; 3],
}

/// A collinear state `m = s e`, `grad m_a = e_a grad s` from spin densities and gradients.
fn collinear_state(up: f64, dn: f64, gup: [f64; 3], gdn: [f64; 3], axis: [f64; 3]) -> Collinear {
    let (n, s) = (up + dn, up - dn);
    let grad_n = std::array::from_fn(|i| gup[i] + gdn[i]);
    let grad_s: [f64; 3] = std::array::from_fn(|i| gup[i] - gdn[i]);
    Collinear {
        fields: Fields {
            n,
            m: std::array::from_fn(|a| s * axis[a]),
            grad_n,
            grad_m: std::array::from_fn(|i| std::array::from_fn(|a| grad_s[i] * axis[a])),
        },
        axis,
    }
}

fn axis_choice(rng: &mut Rng, random: bool) -> [f64; 3] {
    if random {
        rng.unit()
    } else {
        let mut e = [0.; 3];
        e[(rng.next() % 3) as usize] = if rng.uniform() < 0.5 { -1. } else { 1. };
        e
    }
}

/// The relative size (of `n`) of a frame density `(n -+ |m|) / 2` below which the noncollinear
/// point function takes it as the rounding of zero and sets it to exactly zero. It is the value of
/// `DENSITY_NOISE` in `mandacaru-models/src/frame_clamp.rs` (`pub(crate)` there, so named here
/// once). Two checks keep the two together: a unit test in `frame_clamp.rs` pins
/// `DENSITY_NOISE == 1e-10`, and `the_minority_band_edge` has a case at half the band (inside) and
/// one at twice the band (outside), so a drift of more than a factor 2 fails. A change of the band
/// moves both, and this constant.
const BAND: f64 = 1e-10;

/// The smallest minority ratio `n_min / n` a twin sample draws: one decade above [`BAND`]. The twin
/// invariant holds wherever the minority ratio is above the band; inside it the point function
/// equals the unrestricted one at an exactly zero minority density (`the_minority_band_edge`).
/// Class 3 already reaches a ratio of 5e-10 (`1 - zeta = 1e-9`), five times the band.
const MINORITY_FLOOR: f64 = 10. * BAND;

/// The classes of the raw collinear states (the swap symmetry of the point function, which the
/// band does not touch, and the stencil controls).
const COLLINEAR_CLASSES: [&str; 9] = [
    "zeta < 0.5",
    "0.5 < zeta < 0.9",
    "0.9 < zeta < 0.99",
    "0.99 < zeta < 1 - 1e-9",
    "1 - zeta in 1e-13 .. 1e-9",
    "zeta = 1 exactly (n_dn = 0)",
    "node, s = 0 exactly",
    "n_dn in 2e-12 .. 1e-9, minority gradient parallel and vanishing",
    "density at the cutoff, 2e-11 .. 5e-10",
];

/// The classes of the collinear twin (G1), which compares the point function with the unrestricted
/// one at the true density, so every minority ratio stays above the band (classes 4 and 7 differ
/// from [`COLLINEAR_CLASSES`]). Class 4 overlaps class 3 in `1 - zeta` but straddles `FLOOR`
/// (2e-8), so it still draws the floor path (about 4 of 10 points) and the clear one. In class 7
/// the cap on `n_up` is deliberate: the minority density keeps its absolute range (2e-12 to 1e-9,
/// the neighborhood of the density cutoff) and the majority density is bounded so that the ratio
/// stays at 1e-9 or above.
const TWIN_CLASSES: [&str; 9] = [
    "zeta < 0.5",
    "0.5 < zeta < 0.9",
    "0.9 < zeta < 0.99",
    "0.99 < zeta < 1 - 1e-9",
    "1 - zeta in 2e-9 .. 1e-7 (n_dn / n from 1e-9)",
    "zeta = 1 exactly (n_dn = 0)",
    "node, s = 0 exactly",
    "n_dn in 2e-12 .. 1e-9 with n_dn / n >= 1e-9, minority gradient parallel and vanishing",
    "density at the cutoff, 2e-11 .. 5e-10",
];

/// A raw collinear sample: classes 4 and 7 reach minority ratios far below the band.
fn collinear_sample(rng: &mut Rng, class: usize) -> Collinear {
    // the polarized corner needs the axis along a coordinate (a random one rounds |m|)
    collinear_sample_about(rng, class, class <= 1, false)
}

/// A twin sample: the same classes with every minority ratio above the band (`TWIN_CLASSES`).
fn twin_sample(rng: &mut Rng, class: usize) -> Collinear {
    collinear_sample_about(rng, class, class <= 1, true)
}

/// `above_band` draws classes 4 and 7 with the minority ratio at `MINORITY_FLOOR` or above.
fn collinear_sample_about(
    rng: &mut Rng,
    class: usize,
    random_axis: bool,
    above_band: bool,
) -> Collinear {
    let n = if class == 8 {
        rng.log_between(2e-11, 5e-10)
    } else {
        rng.log_between(1e-5, 50.)
    };
    let sign = if rng.uniform() < 0.5 { -1. } else { 1. };
    let zeta = sign
        * match class {
            0 => rng.between(0., 0.5),
            1 => rng.between(0.5, 0.9),
            2 => rng.between(0.9, 0.99),
            3 => 1. - rng.log_between(1e-9, 1e-2),
            4 if above_band => 1. - rng.log_between(2. * MINORITY_FLOOR, 1e-7),
            4 => 1. - rng.log_between(1e-13, 1e-9),
            6 => 0.,
            8 => rng.between(0., 1.),
            _ => 1.,
        };
    let (mut up, mut dn) = ((n + zeta * n) / 2., (n - zeta * n) / 2.);
    if class == 5 {
        (up, dn) = if zeta > 0. { (n, 0.) } else { (0., n) };
    }
    if class == 7 {
        if above_band {
            dn = rng.log_between(2e-12, 1e-9);
            up = rng.log_between(1e-3, dn / MINORITY_FLOOR);
        } else {
            up = rng.log_between(1e-3, 10.);
            dn = rng.log_between(2e-12, 1e-9);
        }
    }
    let strong = |rng: &mut Rng, d: f64| {
        let a = rng.log_between(0.05, 5.) * d.powf(4. / 3.);
        let u = rng.unit();
        [a * u[0], a * u[1], a * u[2]]
    };
    let gup = strong(rng, up);
    let gdn = match rng.next() % 5 {
        _ if class == 7 => {
            let r = if rng.uniform() < 0.3 {
                0.
            } else {
                rng.log_between(1e-12, 1e-3)
            };
            std::array::from_fn(|i| r * gup[i])
        }
        0 => strong(rng, dn),
        1 => gup,
        2 => gup.map(|v| -v),
        3 => [0.; 3],
        _ => {
            let r = rng.between(-1., 1.);
            gup.map(|v| r * v)
        }
    };
    collinear_state(up, dn, gup, gdn, axis_choice(rng, random_axis))
}

/// The unrestricted energy density and its 16 Pauli partials, from the spin densities and
/// gradients rebuilt from the Pauli fields of the collinear state, with the engine's cutoff.
fn unrestricted(point: &Semilocal, c: &Collinear) -> (f64, [f64; 16], [f64; 16]) {
    let f = &c.fields;
    let e = c.axis;
    let s = dot(f.m, e);
    let gs: [f64; 3] = std::array::from_fn(|i| dot(f.grad_m[i], e));
    let (up, dn) = ((f.n + s) / 2., (f.n - s) / 2.);
    let gup: [f64; 3] = std::array::from_fn(|i| (f.grad_n[i] + gs[i]) / 2.);
    let gdn: [f64; 3] = std::array::from_fn(|i| (f.grad_n[i] - gs[i]) / 2.);
    let (ind_up, ind_dn) = (f64::from(up >= 0.), f64::from(dn >= 0.));
    let (upc, dnc) = (up.max(0.), dn.max(0.));
    let weighted = upc + dnc > WEIGHT_CUTOFF;
    let sig = if weighted {
        [dot(gup, gup), dot(gup, gdn), dot(gdn, gdn)]
    } else {
        [0.; 3]
    };
    let (energy, p) = point.partials([upc, dnc, sig[0], sig[1], sig[2]]).unwrap();
    let mut out = [0.; 16];
    // the sum of the absolute values of the summands of each entry: the round-off the
    // reference itself carries, where a partial is a cancellation of large terms
    let mut terms = [0.; 16];
    out[0] = (ind_up * p[0] + ind_dn * p[1]) / 2.;
    terms[0] = (ind_up * p[0].abs() + ind_dn * p[1].abs()) / 2.;
    for a in 0..3 {
        out[1 + a] = e[a] * (ind_up * p[0] - ind_dn * p[1]) / 2.;
        terms[1 + a] = e[a].abs() * terms[0];
    }
    if weighted {
        for i in 0..3 {
            let phi_up = 2. * p[2] * gup[i] + p[3] * gdn[i];
            let phi_dn = 2. * p[4] * gdn[i] + p[3] * gup[i];
            let size = ((2. * p[2] * gup[i]).abs()
                + (p[3] * gdn[i]).abs()
                + (2. * p[4] * gdn[i]).abs()
                + (p[3] * gup[i]).abs())
                / 2.;
            out[4 + i] = (phi_up + phi_dn) / 2.;
            terms[4 + i] = size;
            for a in 0..3 {
                out[7 + 3 * i + a] = e[a] * (phi_up - phi_dn) / 2.;
                terms[7 + 3 * i + a] = e[a].abs() * size;
            }
        }
    }
    (energy, out, terms)
}

fn group_relative(diff: &[f64; 16], reference: &[f64; 16]) -> f64 {
    // a group that is zero in exact arithmetic (the fluxes of the local-density functional) holds
    // the round-off of its own summation (1e-21 here): it is judged against a billionth of the
    // largest entry of the 16, not against itself
    let overall = reference.iter().fold(0., |s: f64, v| s.max(v.abs()));
    let rel = |r: std::ops::Range<usize>| {
        let scale = r
            .clone()
            .map(|k| reference[k].abs())
            .fold(1e-9 * overall, f64::max);
        let miss = r.map(|k| diff[k].abs()).fold(0., f64::max);
        if scale > 0. {
            miss / scale
        } else {
            miss
        }
    };
    rel(0..4).max(rel(4..16))
}

/// The largest `|diff_k| / terms_k`: the miss in units of the round-off of the reference's own
/// summands (entries with no summand must agree exactly).
fn termwise(diff: &[f64; 16], terms: &[f64; 16]) -> f64 {
    (0..16)
        .map(|k| {
            if terms[k] > 0. {
                diff[k].abs() / terms[k]
            } else {
                diff[k].abs()
            }
        })
        .fold(0., f64::max)
}

/// One collinear sample against the unrestricted reference: the value miss (absolute, relative),
/// the derivative miss in units of the reference's summands, the transverse potential, and whether
/// the point takes the floor path of the layer.
fn collinear_miss(p: &Semilocal, c: &Collinear) -> (f64, f64, f64, f64, bool) {
    miss_against(p, c, c)
}

/// The same, with the unrestricted reference evaluated at another collinear state `twin` (of the
/// same axis): the one with the minority density set to exactly zero, for a state inside the band.
fn miss_against(p: &Semilocal, c: &Collinear, twin: &Collinear) -> (f64, f64, f64, f64, bool) {
    let (reference, partials, terms) = unrestricted(p, twin);
    let mine = evaluate(p, &c.fields).unwrap();
    let diff: [f64; 16] = std::array::from_fn(|k| mine.to_array()[k] - partials[k]);
    let abs = (mine.energy - reference).abs();
    let rel = if reference != 0. {
        abs / reference.abs()
    } else {
        abs
    };
    // the transverse partials of a collinear state are exactly zero
    let e = c.axis;
    let along = |v: [f64; 3]| dot(v, e);
    let transverse = (0..3)
        .map(|a| (mine.m[a] - along(mine.m) * e[a]).abs())
        .fold(0., f64::max);
    let (mu_t, om_t) = scales(&c.fields);
    let floor = mu_t < FLOOR || om_t < FLOOR;
    (abs, rel, termwise(&diff, &terms), transverse, floor)
}

fn collinear_gate(name: &str, relativistic: bool) {
    let p = point(name, relativistic);
    println!("G1 [{name}] relativistic exchange: {relativistic}");
    let per = TOTAL / TWIN_CLASSES.len();
    let mut worst_value = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut worst_deriv = 0.0f64;
    for (ci, label) in TWIN_CLASSES.iter().enumerate() {
        let results = run(per, |i| {
            let mut rng = Rng(0xC0DE_0000 + (ci as u64) * 999_983 + i as u64);
            let c = twin_sample(&mut rng, ci);
            collinear_miss(&p, &c)
        });
        let abs = results.iter().map(|r| r.0).fold(0., f64::max);
        let rel = results.iter().map(|r| r.1).fold(0., f64::max);
        let deriv = results.iter().map(|r| r.2).fold(0., f64::max);
        let transverse = results.iter().map(|r| r.3).fold(0., f64::max);
        let on_floor = results.iter().filter(|r| r.4).count();
        let floor_deriv = results
            .iter()
            .filter(|r| r.4)
            .map(|r| r.2)
            .fold(0., f64::max);
        println!(
            "G1 [{name}] {label}: max |f~ - f| {abs:.2e}, relative {rel:.2e}, \
             derivative miss (per entry, in units of its summands) {deriv:.2e}, transverse potential {transverse:.1e}; \
             {on_floor} of {per} points on the floor path (derivative miss there {floor_deriv:.2e})"
        );
        worst_value = worst_value.max(rel);
        worst_abs = worst_abs.max(abs);
        worst_deriv = worst_deriv.max(deriv);
    }
    println!(
        "G1 [{name}] worst: value relative {worst_value:.2e} (abs {worst_abs:.2e}), derivative {worst_deriv:.2e}"
    );
    // not asserted: the polarized classes with the axis drawn at random. The state is rebuilt from
    // `n_dn = (n - e.m) / 2`, which a random axis rounds at the relative size of the minority
    // density itself, so the reference (not the layer) is ill-conditioned from `zeta = 0.99` on;
    // the 0.9 < zeta < 0.99 class is the one a canted state can reach.
    for ci in 2..=4 {
        let results = run(per, |i| {
            let mut rng = Rng(0xC0DE_0000 + (ci as u64) * 999_983 + i as u64);
            let c = collinear_sample_about(&mut rng, ci, true, true);
            collinear_miss(&p, &c)
        });
        println!(
            "G1 [{name}] {} with a random axis (not asserted): value relative {:.2e}, derivative {:.2e}",
            TWIN_CLASSES[ci],
            results.iter().map(|r| r.1).fold(0., f64::max),
            results.iter().map(|r| r.2).fold(0., f64::max)
        );
    }
    assert!(
        worst_value < 1e-14,
        "G1 [{name}]: value {worst_value:.2e} >= 1e-14"
    );
    assert!(
        worst_deriv < 1e-13,
        "G1 [{name}]: derivative {worst_deriv:.2e} >= 1e-13"
    );
}

/// How a band-edge sample carries its minority density.
#[derive(Clone, Copy)]
enum Edge {
    /// `n_min = ratio * n_maj`.
    Ratio(f64),
    /// `|m| = (1 + k eps) n` with `n` the majority density: a minority frame density of `-k eps n / 2`,
    /// the rounding of a fully polarized state (`k` of either sign).
    Rounding(f64),
}

/// A collinear state whose minority density is `edge`, and its twin with the minority density
/// exactly zero (the same majority density and the same gradients).
fn band_edge_sample(rng: &mut Rng, edge: Edge) -> (Collinear, Collinear) {
    let up = rng.log_between(1e-3, 10.);
    let a = rng.log_between(0.05, 5.) * up.powf(4. / 3.);
    let u = rng.unit();
    let gup = [a * u[0], a * u[1], a * u[2]];
    let r = rng.log_between(1e-12, 1e-3);
    let gdn: [f64; 3] = match rng.next() % 4 {
        0 => [0.; 3],
        1 => gup,
        2 => gup.map(|v| -v),
        _ => gup.map(|v| r * v),
    };
    let axis = axis_choice(rng, false);
    let zero = collinear_state(up, 0., gup, gdn, axis);
    let near = match edge {
        Edge::Ratio(r) => collinear_state(up, r * up, gup, gdn, axis),
        Edge::Rounding(k) => {
            let mut c = zero;
            c.fields.m = axis.map(|e| (1. + k * f64::EPSILON) * up * e);
            c
        }
    };
    (near, zero)
}

/// The band edge of the frame density, as a checked behavior. A minority frame density
/// within `BAND * n` of zero, on either side, is the rounding of a nonnegative quantity and is
/// zero: the point function then equals the unrestricted one at an exactly zero minority density
/// (the collinear limit), which differs from the unrestricted one at the genuine density. Above the
/// band it equals the unrestricted one at the genuine density. The cost, taken on purpose: a genuine
/// minority density below `BAND * n` is treated as zero. The cases at half the band and at twice
/// the band, derived from [`BAND`], make a drift of more than a factor 2 fail. A case marked
/// `distinct` also asserts that the two references differ by far more than the tolerance (a
/// thousand times its derivative gate), so the agreement inside the band is not a vacuous pass.
fn band_edge_gate(name: &str, relativistic: bool) {
    let p = point(name, relativistic);
    // (label, minority density, inside the band, the zero and true references must differ)
    let cases: [(&str, Edge, bool, bool); 8] = [
        ("n_min = 0.5 BAND n", Edge::Ratio(0.5 * BAND), true, true),
        ("n_min = 1e-11 n", Edge::Ratio(1e-11), true, true),
        ("n_min = 1e-13 n", Edge::Ratio(1e-13), true, false),
        ("n_min = 1e-15 n", Edge::Ratio(1e-15), true, false),
        ("|m| = n + 2 eps n", Edge::Rounding(2.), true, false),
        ("|m| = n - 2 eps n", Edge::Rounding(-2.), true, false),
        ("n_min = 2 BAND n", Edge::Ratio(2. * BAND), false, false),
        ("n_min = 1e-9 n", Edge::Ratio(1e-9), false, false),
    ];
    let count = 400;
    let mut worst_value = 0.0f64;
    let mut worst_deriv = 0.0f64;
    for (ci, (label, edge, inside, distinct)) in cases.iter().enumerate() {
        let results = run(count, |i| {
            let mut rng = Rng(0xBA9D_0000 + (ci as u64) * 999_983 + i as u64);
            let (near, zero) = band_edge_sample(&mut rng, *edge);
            let twin = if *inside { &zero } else { &near };
            let miss = miss_against(&p, &near, twin);
            (miss, reference_gap(&p, &near, &zero))
        });
        let rel = results.iter().map(|r| r.0 .1).fold(0., f64::max);
        let deriv = results.iter().map(|r| r.0 .2).fold(0., f64::max);
        let gap = results.iter().map(|r| r.1).fold(0., f64::max);
        println!(
            "band edge [{name}] {label} ({}): value relative {rel:.2e}, derivative {deriv:.2e}; \
             zero-minority against true-density reference, derivative {gap:.2e}",
            if *inside {
                "inside the band, against an exactly zero minority density"
            } else {
                "above the band, against the true density"
            }
        );
        if *distinct {
            assert!(
                gap > 1e3 * BAND_EDGE_DERIVATIVE_GATE,
                "band edge [{name}] {label}: the zero-minority and true-density references differ \
                 by only {gap:.2e}; the agreement inside the band would be vacuous"
            );
        }
        worst_value = worst_value.max(rel);
        worst_deriv = worst_deriv.max(deriv);
    }
    assert!(
        worst_value < 1e-14,
        "band edge [{name}]: value {worst_value:.2e} >= 1e-14"
    );
    assert!(
        worst_deriv < BAND_EDGE_DERIVATIVE_GATE,
        "band edge [{name}]: derivative {worst_deriv:.2e} >= {BAND_EDGE_DERIVATIVE_GATE:.0e}"
    );
}

/// The derivative gate of the twins, in units of the summands of the reference.
const BAND_EDGE_DERIVATIVE_GATE: f64 = 1e-13;

/// The largest `|difference| / summands` between the unrestricted partials at the zero-minority
/// state and at the state with the minority density it carries.
fn reference_gap(p: &Semilocal, near: &Collinear, zero: &Collinear) -> f64 {
    let (_, at_zero, terms) = unrestricted(p, zero);
    let (_, at_near, _) = unrestricted(p, near);
    let diff: [f64; 16] = std::array::from_fn(|k| at_zero[k] - at_near[k]);
    termwise(&diff, &terms)
}

/// G0: the engine's point function has the exact spin-swap symmetry the layer relies on.
fn swap_gate(name: &str, relativistic: bool) {
    let p = point(name, relativistic);
    let per = TOTAL / COLLINEAR_CLASSES.len();
    let mut worst_rel = 0.0f64;
    let mut worst_abs = 0.0f64;
    let mut worst_partial = 0.0f64;
    for (ci, _) in COLLINEAR_CLASSES.iter().enumerate() {
        let results = run(per, |i| {
            let mut rng = Rng(0x5A5A_0000 + (ci as u64) * 777_767 + i as u64);
            let c = collinear_sample(&mut rng, ci);
            let f = &c.fields;
            let s = dot(f.m, c.axis);
            let gs: [f64; 3] = std::array::from_fn(|i| dot(f.grad_m[i], c.axis));
            let (up, dn) = (((f.n + s) / 2.).max(0.), ((f.n - s) / 2.).max(0.));
            let gup: [f64; 3] = std::array::from_fn(|i| (f.grad_n[i] + gs[i]) / 2.);
            let gdn: [f64; 3] = std::array::from_fn(|i| (f.grad_n[i] - gs[i]) / 2.);
            let (uu, ud, dd) = (dot(gup, gup), dot(gup, gdn), dot(gdn, gdn));
            let (a, pa) = p.partials([up, dn, uu, ud, dd]).unwrap();
            let (b, pb) = p.partials([dn, up, dd, ud, uu]).unwrap();
            let abs = (a - b).abs();
            let rel = if a != 0. { abs / a.abs() } else { abs };
            let swapped = [pb[1], pb[0], pb[4], pb[3], pb[2]];
            let scale = pa.iter().map(|v| v.abs()).fold(0., f64::max);
            let partial = (0..5)
                .map(|k| (pa[k] - swapped[k]).abs())
                .fold(0., f64::max)
                / if scale > 0. { scale } else { 1. };
            (abs, rel, partial)
        });
        worst_abs = worst_abs.max(results.iter().map(|r| r.0).fold(0., f64::max));
        worst_rel = worst_rel.max(results.iter().map(|r| r.1).fold(0., f64::max));
        worst_partial = worst_partial.max(results.iter().map(|r| r.2).fold(0., f64::max));
    }
    println!(
        "G0 [{name}] swap symmetry of f over {TOTAL} points: max |f(a) - f(swap a)| {worst_abs:.3e}, \
         relative {worst_rel:.3e}, partials relative to the largest {worst_partial:.3e}"
    );
    assert!(
        worst_rel < 1e-15,
        "G0 [{name}]: relative {worst_rel:.3e} >= 1e-15"
    );
}

// ---- rotations -----------------------------------------------------------------------------

fn rotation(rng: &mut Rng) -> [[f64; 3]; 3] {
    let axis = rng.unit();
    let angle = rng.between(0., 2. * std::f64::consts::PI);
    let (s, c) = angle.sin_cos();
    let k = [
        [0., -axis[2], axis[1]],
        [axis[2], 0., -axis[0]],
        [-axis[1], axis[0], 0.],
    ];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            f64::from(i == j)
                + s * k[i][j]
                + (1. - c) * (0..3).map(|l| k[i][l] * k[l][j]).sum::<f64>()
        })
    })
}

fn apply(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| dot(r[i], v))
}

/// Rotates the spin index of `m` and of every `d_i m` with `spin`, and the space index of
/// `grad n` and of `d_i m` with `space`.
fn rotated(f: &Fields, spin: &[[f64; 3]; 3], space: &[[f64; 3]; 3]) -> Fields {
    let by_spin: [[f64; 3]; 3] = std::array::from_fn(|i| apply(spin, f.grad_m[i]));
    let grad_m = std::array::from_fn(|i| {
        std::array::from_fn(|a| (0..3).map(|j| space[i][j] * by_spin[j][a]).sum())
    });
    Fields {
        n: f.n,
        m: apply(spin, f.m),
        grad_n: apply(space, f.grad_n),
        grad_m,
    }
}

fn rotation_gate(name: &str, relativistic: bool) {
    let p = point(name, relativistic);
    let all = classes();
    let per_class = (TOTAL / 4) / all.len();
    let mut worst_energy = 0.0f64;
    let mut worst_cov = 0.0f64;
    for (ci, class) in all.iter().enumerate() {
        let results = run(per_class, |i| {
            let mut rng = Rng(0xB0B0_0000 + (ci as u64) * 555_557 + i as u64);
            let f = noncollinear(&mut rng, class.mu, class.om, DENSITY_RANGE);
            let (spin, space) = (rotation(&mut rng), rotation(&mut rng));
            let r = rotated(&f, &spin, &space);
            let (a, b) = (evaluate(&p, &f).unwrap(), evaluate(&p, &r).unwrap());
            let rel = if a.energy != 0. {
                (a.energy - b.energy).abs() / a.energy.abs()
            } else {
                (a.energy - b.energy).abs()
            };
            // covariance: potentials rotate with `spin`, fluxes with `spin` and `space`
            let expected = Partials {
                energy: a.energy,
                n: a.n,
                m: apply(&spin, a.m),
                flux_n: apply(&space, a.flux_n),
                flux_m: {
                    let by_spin: [[f64; 3]; 3] = std::array::from_fn(|i| apply(&spin, a.flux_m[i]));
                    std::array::from_fn(|i| {
                        std::array::from_fn(|k| (0..3).map(|j| space[i][j] * by_spin[j][k]).sum())
                    })
                },
            };
            let (e, g) = (expected.to_array(), b.to_array());
            let diff: [f64; 16] = std::array::from_fn(|k| e[k] - g[k]);
            (rel, group_relative(&diff, &e))
        });
        let (class_energy, class_cov) = (
            results.iter().map(|r| r.0).fold(0., f64::max),
            results.iter().map(|r| r.1).fold(0., f64::max),
        );
        println!(
            "rotation [{name}] {}: energy {class_energy:.2e}, covariance {class_cov:.2e}",
            class.name
        );
        worst_energy = worst_energy.max(class_energy);
        worst_cov = worst_cov.max(class_cov);
    }
    println!(
        "rotation [{name}]: max relative |f(R p) - f(p)| {worst_energy:.3e}; covariance of the \
         partials (group max norm) {worst_cov:.3e}"
    );
    assert!(
        worst_energy < 1e-14,
        "rotation [{name}]: {worst_energy:.3e} >= 1e-14"
    );
    assert!(
        worst_cov < 1e-9,
        "rotation [{name}]: covariance {worst_cov:.3e} >= 1e-9"
    );
}

// ---- the crossover -------------------------------------------------------------------------

/// A state with `mu / n = mu_t` and `omega~ = om_t` at the density `n`: `grad n = a n^(4/3)` along
/// `x`, and `d_x m`, `d_y m`, `d_z m` of sizes `p`, `q`, `r` times that along three fixed spin
/// vectors, so `omega~ = 2 p / (1 + p^2 + q^2 + r^2)`. A small `omega~` comes from a small `p` with
/// `q` and `r` of order one (the gradients of `n` and of `m` stay comparable, as in `swept`), not from
/// a huge `q`: that would put `g` far below `C` and a cancellation of the engine's own into the
/// reference of every gate that uses it.
fn prescribed(mu_t: f64, om_t: f64, a: f64, n: f64) -> Fields {
    let (q, r) = if om_t > 0.7 { (0., 0.) } else { (0.7, 0.4) };
    let c0 = 1. + q * q + r * r;
    let p = c0 * om_t / (1. + (1. - c0 * om_t * om_t).max(0.).sqrt());
    let dir = [0.48, -0.6, 0.64];
    let spin = [[0.8, 0.6, 0.], [0., 0.6, 0.8], [0.6, 0., -0.8]];
    // `n`, `m` and the gradients in units of `n` and `n^(4/3)`: `mu / n` and `omega~` do not move
    let slope = a * n.powf(4. / 3.);
    let amplitudes = [p, q, r];
    Fields {
        n,
        m: dir.map(|x| mu_t * n * x),
        grad_n: [slope, 0., 0.],
        grad_m: std::array::from_fn(|i| spin[i].map(|v| amplitudes[i] * slope * v)),
    }
}

fn largest(partials: &[f64; 16]) -> f64 {
    partials.iter().fold(0., |a: f64, b| a.max(b.abs()))
}

/// The step between two evaluations of the same state: the potentials and the fluxes each relative to
/// their own largest entry (they carry different units, and a density range moves one against the other).
fn step_between(x: &Partials, y: &Partials) -> f64 {
    let (a, b) = (x.to_array(), y.to_array());
    group_miss(&a[..4], &b[..4]).max(group_miss(&a[4..], &b[4..]))
}

const CROSSOVER_GUARD: f64 = 1e-11;

fn crossover_gate(name: &str) {
    let p = point(name, false);
    let mut worst = 0.0f64;
    let boundary = SERIES_BELOW;
    // the gradient scale `a` and the density `n` (the states over three decades of density)
    for (a, n) in [(0.3, 1.), (1., 1.), (0.5, 1e-3), (0.5, 30.)] {
        // mu / n at the switch, omega~ above it
        for om_t in [1.0, 0.3, 0.1] {
            let f = prescribed(boundary, om_t, a, n);
            let step = |other: Regime| {
                let m = evaluate_with(&p, &f, Regime::Mixture).unwrap();
                let s = evaluate_with(&p, &f, other).unwrap();
                assert_eq!(
                    m.energy, s.energy,
                    "the value must not depend on the regime"
                );
                step_between(&m, &s)
            };
            let st = step(Regime::SmallMu);
            println!(
                "crossover [{name}] a {a} mu/n {boundary:e} omega~ {om_t:e} (measured {:?}): \
                 value step 0, potential step mixture - small mu {st:.2e}",
                scales(&f)
            );
            worst = worst.max(st);
        }
        // omega~ at the switch, mu / n above it
        for mu_t in [0.3, 0.1] {
            let f = prescribed(mu_t, boundary, a, n);
            let m = evaluate_with(&p, &f, Regime::Mixture).unwrap();
            let s = evaluate_with(&p, &f, Regime::SmallOmega).unwrap();
            assert_eq!(
                m.energy, s.energy,
                "the value must not depend on the regime"
            );
            let st = step_between(&m, &s);
            println!(
                "crossover [{name}] a {a} omega~ {boundary:e} mu/n {mu_t:e} (measured {:?}): \
                 value step 0, potential step mixture - small omega {st:.2e}",
                scales(&f)
            );
            worst = worst.max(st);
        }
    }
    // the nominal 1e-13 holds for the model sweep, whose gradient part is of the size of the density
    // part; on the engine's function the mixture quotient loses `eps |h| / (omega~ |gradient part of
    // h|)`, which grows as the density gradient falls (`a` is the gradient scale), so this is a
    // regression guard at about three times the measured worst, not the nominal gate
    println!("crossover [{name}]: worst potential step {worst:.2e} (guard {CROSSOVER_GUARD:.0e}, the nominal gate 1e-13 is the model sweep's)");
    assert!(
        worst <= CROSSOVER_GUARD,
        "crossover [{name}]: {worst:.2e} > {CROSSOVER_GUARD:.0e}"
    );
}

/// The potential across the floor (path switch): the same point just below and just above.
fn floor_gate(name: &str) {
    let p = point(name, false);
    let floor = FLOOR;
    let mut worst = 0.0f64;
    for n in [1e-3, 1., 30.] {
        for om_t in [1.0, 0.3, 1e-2] {
            let lo = evaluate(&p, &prescribed(floor * (1. - 1e-9), om_t, 0.5, n)).unwrap();
            let hi = evaluate(&p, &prescribed(floor * (1. + 1e-9), om_t, 0.5, n)).unwrap();
            let st = step_between(&lo, &hi);
            println!(
                "floor [{name}] n {n:e} mu/n at the floor, omega~ {om_t:e}: step {st:.2e} (potentials {:.2e}, fluxes {:.2e})",
                group_miss(&lo.to_array()[..4], &hi.to_array()[..4]),
                group_miss(&lo.to_array()[4..], &hi.to_array()[4..])
            );
            worst = worst.max(st);
        }
        for mu_t in [0.3, 1e-2] {
            let lo = evaluate(&p, &prescribed(mu_t, floor * (1. - 1e-9), 0.5, n)).unwrap();
            let hi = evaluate(&p, &prescribed(mu_t, floor * (1. + 1e-9), 0.5, n)).unwrap();
            let st = step_between(&lo, &hi);
            println!(
                "floor [{name}] n {n:e} omega~ at the floor, mu/n {mu_t:e}: step {st:.2e} (potentials {:.2e}, fluxes {:.2e})",
                group_miss(&lo.to_array()[..4], &hi.to_array()[..4]),
                group_miss(&lo.to_array()[4..], &hi.to_array()[4..])
            );
            worst = worst.max(st);
        }
    }
    println!("floor [{name}]: worst potential step across the floor {worst:.2e} (gate 1e-13)");
    assert!(worst <= 1e-13, "floor [{name}]: {worst:.2e} > 1e-13");
}

// ---- G9: the torque ------------------------------------------------------------------------

/// A closed-form noncollinear field: a spin spiral of varying cone angle and amplitude on a
/// modulated density. `n(r)` and `m(r)` at the point `r`.
struct Field {
    k: [[f64; 3]; 4],
    n0: f64,
    spiral: bool,
}

impl Field {
    fn new(rng: &mut Rng, spiral: bool) -> Self {
        Self {
            k: std::array::from_fn(|_| {
                let u = rng.unit();
                let q = rng.between(0.3, 1.2);
                [q * u[0], q * u[1], q * u[2]]
            }),
            n0: rng.log_between(0.02, 2.),
            spiral,
        }
    }
    fn at(&self, r: [f64; 3]) -> (f64, [f64; 3]) {
        let n = self.n0 * (1. + 0.25 * dot(self.k[0], r).sin());
        let amplitude = n * (0.55 + 0.15 * dot(self.k[1], r).cos());
        if self.spiral {
            let theta = 0.9 + 0.5 * dot(self.k[2], r).sin();
            let phi = 0.4 + dot(self.k[3], r);
            (
                n,
                [
                    amplitude * theta.sin() * phi.cos(),
                    amplitude * theta.sin() * phi.sin(),
                    amplitude * theta.cos(),
                ],
            )
        } else {
            // collinear control: the sign of the magnetization changes through a node
            let s = amplitude * (dot(self.k[2], r) + 0.3).sin() / 0.8_f64.max(1.);
            (n, [0.6 * s, -0.48 * s, 0.64 * s])
        }
    }
    /// The Pauli fields with gradients from sixth-order central differences of the closed form.
    fn fields(&self, r: [f64; 3]) -> Fields {
        let h = 1e-2;
        let d = |i: usize, axis: &dyn Fn(f64) -> f64| -> f64 {
            let _ = i;
            let f = |s: f64| axis(s);
            (45. * (f(h) - f(-h)) - 9. * (f(2. * h) - f(-2. * h)) + (f(3. * h) - f(-3. * h)))
                / (60. * h)
        };
        let (n, m) = self.at(r);
        let shifted = |i: usize, s: f64| {
            let mut x = r;
            x[i] += s;
            self.at(x)
        };
        let grad_n = std::array::from_fn(|i| d(i, &|s| shifted(i, s).0));
        let grad_m =
            std::array::from_fn(|i| std::array::from_fn(|a| d(i, &|s| shifted(i, s).1[a])));
        Fields {
            n,
            m,
            grad_n,
            grad_m,
        }
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `-div(m x Phi_m)`, `m x (Y_m - div Phi_m)` and their scale at `r`.
fn torque(p: &Semilocal, field: &Field, r: [f64; 3]) -> ([f64; 3], [f64; 3], f64) {
    let at = |x: [f64; 3]| {
        let f = field.fields(x);
        let out = evaluate(p, &f).unwrap();
        (f, out)
    };
    let h = 4e-3;
    let (f0, out0) = at(r);
    let mut div_phi = [0.; 3];
    let mut div_cross = [0.; 3];
    for i in 0..3 {
        let probe = |s: f64| {
            let mut x = r;
            x[i] += s;
            let (f, out) = at(x);
            (out.flux_m[i], cross3(f.m, out.flux_m[i]))
        };
        let (plus1, minus1) = (probe(h), probe(-h));
        let (plus2, minus2) = (probe(2. * h), probe(-2. * h));
        for a in 0..3 {
            div_phi[a] +=
                (8. * (plus1.0[a] - minus1.0[a]) - (plus2.0[a] - minus2.0[a])) / (12. * h);
            div_cross[a] +=
                (8. * (plus1.1[a] - minus1.1[a]) - (plus2.1[a] - minus2.1[a])) / (12. * h);
        }
    }
    let b_xc: [f64; 3] = std::array::from_fn(|a| out0.m[a] - div_phi[a]);
    let direct = cross3(f0.m, b_xc);
    let flux_form = div_cross.map(|v| -v);
    let scale =
        dot(f0.m, f0.m).sqrt() * dot(out0.m, out0.m).sqrt().max(dot(div_phi, div_phi).sqrt());
    (direct, flux_form, scale)
}

fn torque_gate(name: &str) {
    let p = point(name, false);
    let mut worst_identity = 0.0f64;
    let mut smallest_torque = f64::INFINITY;
    let mut worst_control = 0.0f64;
    let samples = 60;
    for i in 0..samples {
        let mut rng = Rng(0x7070_0000 + i);
        let r = [
            rng.between(-2., 2.),
            rng.between(-2., 2.),
            rng.between(-2., 2.),
        ];
        let spiral = Field::new(&mut rng, true);
        let (direct, flux_form, scale) = torque(&p, &spiral, r);
        let identity = (0..3)
            .map(|a| (direct[a] - flux_form[a]).abs())
            .fold(0., f64::max)
            / scale;
        let size = dot(flux_form, flux_form).sqrt() / scale;
        worst_identity = worst_identity.max(identity);
        smallest_torque = smallest_torque.min(size);
        let control = Field::new(&mut rng, false);
        let (d2, f2, s2) = torque(&p, &control, r);
        worst_control = worst_control.max(dot(d2, d2).sqrt().max(dot(f2, f2).sqrt()) / s2);
    }
    println!(
        "G9 [{name}]: spiral: |m x (Y_m - div Phi_m) + div(m x Phi_m)| / scale {worst_identity:.2e}, \
         smallest |div(m x Phi_m)| / scale {smallest_torque:.2e}; collinear control: torque / scale \
         {worst_control:.2e}"
    );
    if name == "lda" {
        assert!(smallest_torque < 1e-12, "the local-frame LDA has no torque");
    } else {
        assert!(
            smallest_torque > 1e-4,
            "G9 [{name}]: the torque of a spiral vanished"
        );
        assert!(
            worst_identity < 1e-6,
            "G9 [{name}]: the Noether identity broke"
        );
        assert!(
            worst_control < 1e-8,
            "G9 [{name}]: the collinear control has a torque"
        );
    }
}

/// The rigid-rotation identity `m x Y_m + sum_i d_i m x Phi_{m,i} = 0` at every point (the
/// invariance of the energy density under a rotation of all spin vectors), in units of its terms.
fn noether_gate(name: &str, relativistic: bool) {
    let p = point(name, relativistic);
    let all = classes();
    let per_class = TOTAL / all.len();
    let mut worst = 0.0f64;
    for (ci, class) in all.iter().enumerate() {
        let results = run(per_class, |i| {
            let mut rng = Rng(0xD00D_0000 + (ci as u64) * 444_443 + i as u64);
            let f = noncollinear(&mut rng, class.mu, class.om, DENSITY_RANGE);
            let out = evaluate(&p, &f).unwrap();
            let mut sum = cross3(f.m, out.m);
            let mut scale = dot(f.m, f.m).sqrt() * dot(out.m, out.m).sqrt();
            for i in 0..3 {
                let c = cross3(f.grad_m[i], out.flux_m[i]);
                for a in 0..3 {
                    sum[a] += c[a];
                }
                scale +=
                    dot(f.grad_m[i], f.grad_m[i]).sqrt() * dot(out.flux_m[i], out.flux_m[i]).sqrt();
            }
            let miss = dot(sum, sum).sqrt();
            let torque = dot(cross3(f.m, out.m), cross3(f.m, out.m)).sqrt();
            (
                if scale > 0. { miss / scale } else { miss },
                if scale > 0. { torque / scale } else { 0. },
            )
        });
        let miss = results.iter().map(|r| r.0).fold(0., f64::max);
        let torque = results.iter().map(|r| r.1).fold(0., f64::max);
        println!(
            "Noether [{name}] {}: max |m x Y_m + sum_i d_i m x Phi_i| / scale {miss:.2e} (the pointwise \
             |m x Y_m| / scale reaches {torque:.2e})",
            class.name
        );
        worst = worst.max(miss);
    }
    println!("Noether [{name}]: worst {worst:.2e} (gate 1e-13)");
    assert!(worst < 1e-13, "Noether [{name}]: {worst:.2e} >= 1e-13");
}

// ---- the gates per functional -------------------------------------------------------------

macro_rules! functional_gates {
    (
        $module:ident, $name:expr, relativistic: $rel:expr, components: $component:expr,
        swap: [$(#[$swap:meta])*],
        twin: [$(#[$twin:meta])*],
        torque_identity: [$(#[$noether:meta])*],
        rotation: [$(#[$rotation:meta])*],
        partials: [$(#[$partials:meta])*],
        componentwise: [$(#[$componentwise:meta])*],
        directional: [$(#[$directional:meta])*]
    ) => {
        mod $module {
            use super::*;

            $(#[$swap])*
            #[test]
            fn g0_swap_symmetry() {
                swap_gate($name, $rel);
            }
            $(#[$twin])*
            #[test]
            fn g1_collinear_twin() {
                collinear_gate($name, $rel);
            }
            #[test]
            fn the_minority_band_edge() {
                band_edge_gate($name, $rel);
            }
            $(#[$noether])*
            #[test]
            fn rotation_identity_of_the_torque() {
                noether_gate($name, $rel);
            }
            $(#[$rotation])*
            #[test]
            fn rigid_rotation() {
                rotation_gate($name, $rel);
            }
            $(#[$partials])*
            #[test]
            fn partials_against_central_differences_along_random_directions() {
                gate(
                    "partials, random direction",
                    $name,
                    $rel,
                    Fd::EnergyAlong,
                    TOTAL,
                    GATE_PARTIALS,
                    |p, f, rng| partials_direction_error(p, f, rng, fd_noise($name)),
                );
            }
            $(#[$componentwise])*
            #[test]
            fn partials_against_central_differences_componentwise() {
                gate(
                    "partials, componentwise",
                    $name,
                    $rel,
                    Fd::EnergyAlongAxes,
                    $component,
                    GATE_PARTIALS,
                    |p, f, _| partials_error(p, f),
                );
            }
            $(#[$directional])*
            #[test]
            fn directional_derivative_against_central_differences() {
                gate("directional", $name, $rel, Fd::PartialsAlong, TOTAL, GATE_DIRECTIONAL, |p, f, rng| {
                    directional_error(p, f, rng)
                });
            }
        }
    };
}

functional_gates!(
    lda, "lda", relativistic: false, components: 2400,
    swap: [], twin: [], torque_identity: [], rotation: [], partials: [], componentwise: [],
    directional: []
);
functional_gates!(
    pbe, "pbe", relativistic: false, components: 2400,
    swap: [], twin: [], torque_identity: [], rotation: [], partials: [], componentwise: [],
    directional: []
);
functional_gates!(
    pbe_rvv10_semilocal, "pbe+rvv10", relativistic: false, components: 2400,
    swap: [], twin: [], torque_identity: [], rotation: [], partials: [], componentwise: [],
    directional: []
);
functional_gates!(
    pbe_relativistic, "pbe", relativistic: true, components: 2400,
    swap: [], twin: [], torque_identity: [], rotation: [], partials: [], componentwise: [],
    directional: []
);

#[test]
fn crossover_potential_step_pbe() {
    crossover_gate("pbe");
    floor_gate("pbe");
}
#[test]
fn crossover_potential_step_hse06() {
    crossover_gate("hse06");
    floor_gate("hse06");
}
#[test]
fn g9_torque_pbe() {
    torque_gate("pbe");
}
#[test]
fn g9_torque_hse06() {
    torque_gate("hse06");
}
#[test]
fn g9_torque_lda_is_zero() {
    torque_gate("lda");
}

/// The control for the finite-difference gates: the same stencil on the collinear point function
/// itself, at the arguments of collinear states with `zeta < 0.9`. A point function with a kink in
/// its slope (the hybrid's hole model has one) shows the same fraction of unsmooth
/// stencils here as the layer does.
fn stencil_control(name: &str, count: usize) {
    let p = point(name, false);
    let results = run(count, |i| {
        let mut rng = Rng(0xFACE_0000 + i as u64);
        let c = collinear_sample(&mut rng, i % 2);
        let f = &c.fields;
        let s = dot(f.m, c.axis);
        let gs: [f64; 3] = std::array::from_fn(|k| dot(f.grad_m[k], c.axis));
        let (up, dn) = ((f.n + s) / 2., (f.n - s) / 2.);
        let gup: [f64; 3] = std::array::from_fn(|k| (f.grad_n[k] + gs[k]) / 2.);
        let gdn: [f64; 3] = std::array::from_fn(|k| (f.grad_n[k] - gs[k]) / 2.);
        let x = [up, dn, dot(gup, gup), dot(gup, gdn), dot(gdn, gdn)];
        // the five arguments, each stepped by `RHO` of its own size, along a random direction
        let dir: [f64; 5] = std::array::from_fn(|k| rng.normal() * x[k].abs().max(1e-300));
        let eval = |y: &[f64; 5]| {
            p.partials(*y)
                .ok()
                .map(|(e, d)| [e, d[0], d[1], d[2], d[3], d[4]])
        };
        let central = |step: f64| -> Option<f64> {
            let plus: [f64; 5] = std::array::from_fn(|k| x[k] + step * dir[k]);
            let minus: [f64; 5] = std::array::from_fn(|k| x[k] - step * dir[k]);
            Some((eval(&plus)?[0] - eval(&minus)?[0]) / (2. * step))
        };
        let (d1, d2, d4) = (central(RHO)?, central(RHO / 2.)?, central(RHO / 4.)?);
        let (r1, r2) = ((4. * d2 - d1) / 3., (4. * d4 - d2) / 3.);
        let best = (16. * r2 - r1) / 15.;
        let (e, partials) = p.partials(x).ok()?;
        let analytic: f64 = (0..5).map(|k| partials[k] * dir[k]).sum();
        let size: f64 = (0..5).map(|k| (partials[k] * dir[k]).abs()).sum();
        Some((
            (r2 - r1).abs() / size,
            (best - analytic).abs() / size,
            e.abs() / size,
        ))
    });
    let mut gaps: Vec<f64> = results.iter().flatten().map(|r| r.0).collect();
    let mut errs: Vec<f64> = results.iter().flatten().map(|r| r.1).collect();
    gaps.sort_by(f64::total_cmp);
    errs.sort_by(f64::total_cmp);
    let q = |v: &[f64], p: f64| v[((v.len() - 1) as f64 * p) as usize];
    let unsmooth = gaps.iter().filter(|g| **g > 3e-8).count();
    println!(
        "control [{name}]: {} stencils on the collinear point function; gap |R2 - R1| / size quantiles 50% {:.1e} 90% {:.1e} 95% {:.1e} 99% {:.1e}; above 3e-8: {:.2}%; \
         miss of the sixth-order estimate quantiles 50% {:.1e} 90% {:.1e} 99% {:.1e} max {:.1e}",
        gaps.len(),
        q(&gaps, 0.5),
        q(&gaps, 0.9),
        q(&gaps, 0.95),
        q(&gaps, 0.99),
        100. * unsmooth as f64 / gaps.len() as f64,
        q(&errs, 0.5),
        q(&errs, 0.9),
        q(&errs, 0.99),
        errs.last().unwrap()
    );
}

#[test]
fn stencil_control_pbe() {
    stencil_control("pbe", 20_000);
}

#[test]
fn stencil_control_hse06() {
    stencil_control("hse06", 6_000);
}

// ---- the small-argument sweep on a model with a closed form ---------------------------------
//
// The layer divides by `mu` and `omega` where `m` or `w` is small, and replaces the quotient there
// by two-node rules and by the point Hessian. The engine's own function cannot be evaluated beyond
// double precision here, so the reference is a swap-symmetric polynomial model of the same five
// arguments (a fifth-order term in `mu` included, where a two-node rule truncates). Its energy
// density `a(nu, W) + kappa d(nu, W)` is built in polynomial arithmetic with no quotient, so the
// value, the 16 partials and the directional derivative of the partials (the Hessian applied to a
// direction) are exact to a few ulps at every `mu / n` and `omega~`.

/// A value, its gradient in `N` variables, and the derivative of the value and of the gradient along
/// one fixed direction (forward mode over a gradient).
#[derive(Clone, Copy)]
struct HJet<const N: usize> {
    v: f64,
    dv: f64,
    g: [f64; N],
    dg: [f64; N],
}

impl<const N: usize> HJet<N> {
    fn constant(v: f64) -> Self {
        Self {
            v,
            dv: 0.,
            g: [0.; N],
            dg: [0.; N],
        }
    }
    fn variable(v: f64, along: f64, axis: usize) -> Self {
        let mut g = [0.; N];
        g[axis] = 1.;
        Self {
            v,
            dv: along,
            g,
            dg: [0.; N],
        }
    }
}

impl<const N: usize> Add for HJet<N> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            v: self.v + b.v,
            dv: self.dv + b.dv,
            g: std::array::from_fn(|i| self.g[i] + b.g[i]),
            dg: std::array::from_fn(|i| self.dg[i] + b.dg[i]),
        }
    }
}
impl<const N: usize> Sub for HJet<N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            v: self.v - b.v,
            dv: self.dv - b.dv,
            g: std::array::from_fn(|i| self.g[i] - b.g[i]),
            dg: std::array::from_fn(|i| self.dg[i] - b.dg[i]),
        }
    }
}
impl<const N: usize> Mul for HJet<N> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        Self {
            v: self.v * b.v,
            dv: self.dv * b.v + self.v * b.dv,
            g: std::array::from_fn(|i| self.g[i] * b.v + self.v * b.g[i]),
            dg: std::array::from_fn(|i| {
                self.dg[i] * b.v + self.g[i] * b.dv + self.dv * b.g[i] + self.v * b.dg[i]
            }),
        }
    }
}

trait Ring: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn k(v: f64) -> Self;
}
impl<const N: usize> Ring for HJet<N> {
    fn k(v: f64) -> Self {
        Self::constant(v)
    }
}

fn power<R: Ring>(z: R, p: u32) -> R {
    (1..p).fold(z, |a, _| a * z)
}

/// The model `f(n_up, n_dn, s_uu, s_ud, s_dd)`: swap symmetric, polynomial, of degree nine in the
/// densities and in the gradient contractions.
fn model<R: Ring>(a: [R; 5]) -> R {
    let [x, y, u, t, w] = a;
    let p = |z: R| power(z, 2) + R::k(0.7) * power(z, 4) + R::k(0.3) * power(z, 6);
    let q = |x: R, y: R| power(x, 5) + R::k(0.4) * power(x, 2) * power(y, 3) + R::k(0.25) * x * y;
    let s = x * y * (x + y) + R::k(0.5) * power(x, 2) * power(y, 2);
    p(x) + p(y)
        + u * q(x, y)
        + w * q(y, x)
        + t * s
        + R::k(0.1) * (u * u * x + w * w * y)
        + R::k(0.05) * u * w * (x + y)
        + R::k(0.5) * (power(u, 3) * x * x + power(w, 3) * y * y)
        + R::k(0.2) * (power(u, 5) * x + power(w, 5) * y)
        // order nine in each variable, in units where the singularity of the point function is
        // at distance one (`n = 1`, `2 u` of order one): these are what a four-node rule truncates
        + R::k(0.05) * (power(R::k(2.) * x, 9) * u + power(R::k(2.) * y, 9) * w)
        + R::k(0.05) * (power(R::k(2.) * u, 9) * x + power(R::k(2.) * w, 9) * y)
}

struct Model;

impl CollinearPoint for Model {
    fn partials(&self, x: [f64; 5]) -> mandacaru_math::Result<(f64, [f64; 5])> {
        let a: [HJet<5>; 5] = std::array::from_fn(|i| HJet::variable(x[i], 0., i));
        let f = model(a);
        Ok((f.v, f.g))
    }
    fn hessian(&self, x: [f64; 5]) -> mandacaru_math::Result<(f64, [f64; 5], [[f64; 5]; 5])> {
        let mut h = [[0.; 5]; 5];
        let mut first = (0., [0.; 5]);
        for k in 0..5 {
            let a: [HJet<5>; 5] =
                std::array::from_fn(|i| HJet::variable(x[i], f64::from(i == k), i));
            let f = model(a);
            first = (f.v, f.g);
            for j in 0..5 {
                h[j][k] = f.dg[j];
            }
        }
        Ok((first.0, first.1, h))
    }
}

const DEGREE_MU: usize = 9;
const DEGREE_BETA: usize = 9;

/// A polynomial in `mu` and in the signed branch gradient `beta`, with `HJet<16>` coefficients
/// (functions of the 16 Pauli fields), truncated above the degrees the model reaches.
#[derive(Clone, Copy)]
struct BiPoly {
    c: [[HJet<16>; DEGREE_BETA + 1]; DEGREE_MU + 1],
    /// which coefficients are not identically zero (the products below skip the others)
    used: [[bool; DEGREE_BETA + 1]; DEGREE_MU + 1],
}

impl BiPoly {
    fn with(i: usize, j: usize, v: HJet<16>) -> Self {
        let mut c = [[HJet::<16>::constant(0.); DEGREE_BETA + 1]; DEGREE_MU + 1];
        let mut used = [[false; DEGREE_BETA + 1]; DEGREE_MU + 1];
        c[i][j] = v;
        used[i][j] = true;
        Self { c, used }
    }
}

impl Add for BiPoly {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| std::array::from_fn(|j| self.c[i][j] + b.c[i][j])),
            used: std::array::from_fn(|i| std::array::from_fn(|j| self.used[i][j] || b.used[i][j])),
        }
    }
}
impl Sub for BiPoly {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            c: std::array::from_fn(|i| std::array::from_fn(|j| self.c[i][j] - b.c[i][j])),
            used: std::array::from_fn(|i| std::array::from_fn(|j| self.used[i][j] || b.used[i][j])),
        }
    }
}
impl Mul for BiPoly {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let mut c = [[HJet::<16>::constant(0.); DEGREE_BETA + 1]; DEGREE_MU + 1];
        let mut used = [[false; DEGREE_BETA + 1]; DEGREE_MU + 1];
        for i in 0..=DEGREE_MU {
            for j in 0..=DEGREE_BETA {
                if !self.used[i][j] {
                    continue;
                }
                for k in 0..=(DEGREE_MU - i) {
                    for l in 0..=(DEGREE_BETA - j) {
                        if b.used[k][l] {
                            c[i + k][j + l] = c[i + k][j + l] + self.c[i][j] * b.c[k][l];
                            used[i + k][j + l] = true;
                        }
                    }
                }
            }
        }
        Self { c, used }
    }
}
impl Ring for BiPoly {
    fn k(v: f64) -> Self {
        Self::with(0, 0, HJet::constant(v))
    }
}

/// The exact energy density of the model through the layer's own definition, its 16 partials, and
/// the derivative of those partials along `dir`.
struct Exact {
    energy: f64,
    partials: [f64; 16],
    tangent: [f64; 16],
    /// the largest coefficient the swap symmetry says must vanish, relative to the largest kept
    asymmetry: f64,
}

fn exact(fields: &Fields, dir: &[f64; 16]) -> Exact {
    let x = fields.to_array();
    let v: [HJet<16>; 16] = std::array::from_fn(|k| HJet::variable(x[k], dir[k], k));
    let (n, m) = (v[0], [v[1], v[2], v[3]]);
    let gn = [v[4], v[5], v[6]];
    let gm: [[HJet<16>; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|a| v[7 + 3 * i + a]));
    let dot3 = |a: [HJet<16>; 3], b: [HJet<16>; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let nu = dot3(m, m);
    let g = dot3(gn, gn);
    let c = dot3(gm[0], gm[0]) + dot3(gm[1], gm[1]) + dot3(gm[2], gm[2]);
    let w: [HJet<16>; 3] =
        std::array::from_fn(|a| gn[0] * gm[0][a] + gn[1] * gm[1][a] + gn[2] * gm[2][a]);
    let big_w = dot3(w, w);
    let kappa = dot3(w, m);
    let quarter = HJet::constant(0.25);
    let half = (g + c) * quarter;
    let ud = (g - c) * quarter;
    let h2 = HJet::constant(0.5);
    let x_up = BiPoly::with(0, 0, n * h2) + BiPoly::with(1, 0, h2);
    let x_dn = BiPoly::with(0, 0, n * h2) - BiPoly::with(1, 0, h2);
    let s_uu = BiPoly::with(0, 0, half) + BiPoly::with(0, 1, h2);
    let s_dd = BiPoly::with(0, 0, half) - BiPoly::with(0, 1, h2);
    let s_ud = BiPoly::with(0, 0, ud);
    let poly = model([x_up, x_dn, s_uu, s_ud, s_dd]);
    // `mu^i beta^j` with `i`, `j` even is `nu^(i/2) W^(j/2)`; with both odd it is `kappa nu^((i-1)/2)
    // W^((j-1)/2)`; the other parities cancel by the swap symmetry
    let mut powers_nu = vec![HJet::<16>::constant(1.)];
    let mut powers_w = vec![HJet::<16>::constant(1.)];
    for _ in 0..DEGREE_MU {
        powers_nu.push(powers_nu[powers_nu.len() - 1] * nu);
        powers_w.push(powers_w[powers_w.len() - 1] * big_w);
    }
    let mut total = HJet::<16>::constant(0.);
    let (mut kept, mut dropped) = (0.0f64, 0.0f64);
    for i in 0..=DEGREE_MU {
        for j in 0..=DEGREE_BETA {
            let coefficient = poly.c[i][j];
            if i % 2 == 0 && j % 2 == 0 {
                total = total + coefficient * powers_nu[i / 2] * powers_w[j / 2];
                kept = kept.max(coefficient.v.abs());
            } else if i % 2 == 1 && j % 2 == 1 {
                total =
                    total + coefficient * kappa * powers_nu[(i - 1) / 2] * powers_w[(j - 1) / 2];
                kept = kept.max(coefficient.v.abs());
            } else {
                dropped = dropped.max(coefficient.v.abs());
            }
        }
    }
    Exact {
        energy: total.v,
        partials: total.g,
        tangent: total.dg,
        asymmetry: dropped / kept.max(1e-300),
    }
}

/// A state with `n = 1`, `|m| = mu_t`, and `omega~ = om_t` (`grad n` along a random axis; in the
/// frame of `grad n` and two perpendicular axes, `d m` is `p`, `q`, `r` times the gradient
/// of `n`, along three random spin vectors). `aligned` puts `m` along `+-w`.
fn swept(rng: &mut Rng, mu_t: f64, om_t: f64, aligned: Option<f64>) -> Fields {
    let a = rng.log_between(0.5, 1.5);
    let e1 = rng.unit();
    let helper = rng.unit();
    let e2 = {
        let c = cross3(e1, helper);
        let r = dot(c, c).sqrt().max(1e-3);
        [c[0] / r, c[1] / r, c[2] / r]
    };
    let e3 = cross3(e1, e2);
    let (q, r) = if om_t > 0.7 { (0., 0.) } else { (0.7, 0.4) };
    let c0 = 1. + q * q + r * r;
    let p = c0 * om_t / (1. + (1. - c0 * om_t * om_t).max(0.).sqrt());
    let spin = [rng.unit(), rng.unit(), rng.unit()];
    let amplitudes = [p * a, q * a, r * a];
    let axes = [e1, e2, e3];
    // grad_m[i][a] = sum_k axes[k][i] amplitudes[k] spin[k][a]
    let grad_m = std::array::from_fn(|i| {
        std::array::from_fn(|s| {
            (0..3)
                .map(|k| axes[k][i] * amplitudes[k] * spin[k][s])
                .sum::<f64>()
        })
    });
    let direction = match aligned {
        Some(sign) => spin[0].map(|v| sign * v),
        None => rng.unit(),
    };
    Fields {
        n: 1.,
        m: direction.map(|v| mu_t * v),
        grad_n: e1.map(|v| a * v),
        grad_m,
    }
}

/// `max |a - b|` over a group, relative to the largest entry of `b` (absolute if it is zero).
fn group_miss(layer: &[f64], reference: &[f64]) -> f64 {
    let scale = reference.iter().fold(0., |s: f64, v| s.max(v.abs()));
    let miss = layer
        .iter()
        .zip(reference)
        .fold(0., |s: f64, (a, b)| s.max((a - b).abs()));
    if scale > 0. {
        miss / scale
    } else {
        miss
    }
}

/// The decades of the sweep (zero, `1e-14 .. 1e-1`, 0.5 and 0.9) and the neighborhoods of the
/// three thresholds of the layer: 0.9 and 1.1 times [`FLOOR`], [`ORIGIN`] and [`SERIES_BELOW`], and
/// one value between `FLOOR` and `ORIGIN`.
fn sweep_values() -> Vec<f64> {
    let mut v = vec![0.];
    v.extend((1..=14).rev().map(|d| 10f64.powi(-d)));
    v.extend([0.5, 0.9]);
    v.extend([0.9, 1.1].map(|r| r * FLOOR));
    v.extend([0.9, 1.1].map(|r| r * ORIGIN));
    v.push(0.5 * (FLOOR + ORIGIN));
    v.extend([0.9, 1.1].map(|r| r * SERIES_BELOW));
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}

const SWEEP_SAMPLES: usize = 6;

/// The layer against the exact model, on a grid of `mu / n` (rows) and `omega~` (columns): the
/// worst miss of the potentials (the value and the four potentials), of the fluxes, and of the
/// directional derivative of the partials, in each cell.
fn small_argument_sweep(potential_gate: f64, directional_gate: f64) {
    let values = sweep_values();
    let cells: Vec<(usize, usize)> = (0..values.len())
        .flat_map(|i| (0..values.len()).map(move |j| (i, j)))
        .collect();
    let results = run(cells.len(), |index| {
        let (i, j) = cells[index];
        let (mut potential, mut flux, mut tangent, mut asymmetry) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut auto = Regime::Auto;
        for k in 0..SWEEP_SAMPLES {
            let mut rng = Rng(0x5EED_0000 + (index * SWEEP_SAMPLES + k) as u64);
            let aligned = match k {
                0 => Some(1.),
                1 => Some(-1.),
                _ => None,
            };
            let f = swept(&mut rng, values[i], values[j], aligned);
            let change: [f64; 16] = std::array::from_fn(|q| {
                rng.normal()
                    * if q < 4 {
                        1.
                    } else {
                        0.5 * dot(f.grad_n, f.grad_n).sqrt()
                    }
            });
            let e = exact(&f, &change);
            let out = evaluate(&Model, &f).unwrap();
            let (value, slope) = directional(&Model, &f, &Fields::from_array(change)).unwrap();
            assert_eq!(out.energy, value.energy);
            let layer = out.to_array();
            let energy_miss = (out.energy - e.energy).abs() / e.energy.abs().max(1e-300);
            let slope_array = slope.to_array();
            // the potentials (4) and the fluxes (12) are judged by their own largest entry
            potential = potential
                .max(group_miss(&layer[..4], &e.partials[..4]))
                .max(energy_miss);
            flux = flux.max(group_miss(&layer[4..], &e.partials[4..]));
            tangent = tangent
                .max(group_miss(&slope_array[..4], &e.tangent[..4]))
                .max(group_miss(&slope_array[4..], &e.tangent[4..]));
            asymmetry = asymmetry.max(e.asymmetry);
            auto = mandacaru_models::noncollinear_gga::regime_of(&Model, &f).unwrap();
        }
        (potential, flux, tangent, asymmetry, auto)
    });
    let letter = |r: Regime| match r {
        Regime::Mixture => 'M',
        Regime::SmallMu => 'u',
        Regime::SmallOmega => 'w',
        Regime::Corner => 'c',
        Regime::Auto => '?',
    };
    let header: String = values.iter().map(|v| format!("{v:>8.0e}")).collect();
    for (label, pick) in [
        ("energy and potentials", 0usize),
        ("fluxes", 1),
        ("directional derivative of the partials", 2),
    ] {
        println!("model sweep, {label}: rows mu/n, columns omega~ ({header})");
        for (i, mu) in values.iter().enumerate() {
            let row: String = (0..values.len())
                .map(|j| {
                    let r = &results[i * values.len() + j];
                    format!("{:>8.0e}", [r.0, r.1, r.2][pick])
                })
                .collect();
            println!("  {mu:>6.0e} {row}");
        }
    }
    println!("model sweep, regime chosen: rows mu/n, columns omega~");
    for (i, mu) in values.iter().enumerate() {
        let row: String = (0..values.len())
            .map(|j| format!("{:>8}", letter(results[i * values.len() + j].4)))
            .collect();
        println!("  {mu:>6.0e} {row}");
    }
    let worst = results.iter().map(|r| r.0.max(r.1)).fold(0., f64::max);
    let worst_tangent = results.iter().map(|r| r.2).fold(0., f64::max);
    let asymmetry = results.iter().map(|r| r.3).fold(0., f64::max);
    println!(
        "model sweep: worst potential/flux miss {worst:.2e} (gate {potential_gate:.0e}), worst directional miss \
         {worst_tangent:.2e} (gate {directional_gate:.0e}); the model's swap asymmetry (coefficients that must \
         cancel, relative) {asymmetry:.1e}"
    );
    assert!(asymmetry < 1e-14, "the model is not swap symmetric");
    assert!(
        worst < potential_gate,
        "model sweep: potentials {worst:.2e} >= {potential_gate:.0e}"
    );
    assert!(
        worst_tangent < directional_gate,
        "model sweep: directional derivative {worst_tangent:.2e} >= {directional_gate:.0e}"
    );
}

/// The directional derivative of the partials, against the exact Hessian of the model: the nominal
/// gate is 1e-7 against central differences on the engine's functions (met, see the gates above). On
/// the model, whose third derivatives are large by construction, the band `omega~` in
/// `[1.8e-8, 3.3e-8]` around `FLOOR` and `ORIGIN` reaches 1.4e-7: the slope of a Hessian-derived value
/// needs a third derivative the point function does not give. The assertion here is a regression
/// guard just above that measured worst.
const MODEL_DIRECTIONAL_GUARD: f64 = 2e-7;

#[test]
fn small_argument_sweep_against_the_exact_model() {
    small_argument_sweep(1e-13, MODEL_DIRECTIONAL_GUARD);
}

/// The engine's function has no reference beyond double precision here. This prints, by decade of
/// `mu / n` (rows) and `omega~` (columns), how far each forced estimate of `d` lands from the one
/// the layer chooses: where an estimate is valid the two agree to the smaller of their errors, where
/// it is not (a quotient of differences below its floor, a rule above its radius) the miss shows the
/// decade where it breaks. Not asserted: the crossover gate asserts the steps at the switches.
fn forced_regime_sweep(name: &str) {
    let p = point(name, false);
    let values = sweep_values();
    let forced = [
        (Regime::Mixture, "mixture"),
        (Regime::SmallMu, "small mu"),
        (Regime::SmallOmega, "small omega"),
        (Regime::Corner, "corner"),
    ];
    let cells: Vec<(usize, usize)> = (0..values.len())
        .flat_map(|i| (0..values.len()).map(move |j| (i, j)))
        .collect();
    let results = run(cells.len(), |index| {
        let (i, j) = cells[index];
        let mut worst = [None::<f64>; 4];
        for k in 0..SWEEP_SAMPLES / 2 {
            let mut rng = Rng(0xF0F0_0000 + (index * SWEEP_SAMPLES + k) as u64);
            let f = swept(&mut rng, values[i], values[j], None);
            let auto = evaluate(&p, &f).unwrap().to_array();
            let reference = largest(&auto);
            for (slot, (regime, _)) in worst.iter_mut().zip(&forced) {
                if let Ok(out) = evaluate_with(&p, &f, *regime) {
                    let miss = out
                        .to_array()
                        .iter()
                        .zip(&auto)
                        .fold(0., |s: f64, (a, b)| s.max((a - b).abs()))
                        / reference;
                    *slot = Some(slot.unwrap_or(0.).max(miss));
                }
            }
        }
        worst
    });
    let header: String = values.iter().map(|v| format!("{v:>8.0e}")).collect();
    for (r, (_, label)) in forced.iter().enumerate() {
        println!("forced regime sweep [{name}], {label} against the layer's choice: rows mu/n, columns omega~ ({header})");
        for (i, mu) in values.iter().enumerate() {
            let row: String = (0..values.len())
                .map(|j| match results[i * values.len() + j][r] {
                    Some(v) => format!("{v:>8.0e}"),
                    None => format!("{:>8}", "-"),
                })
                .collect();
            println!("  {mu:>6.0e} {row}");
        }
    }
}

#[test]
fn forced_regime_sweep_pbe() {
    forced_regime_sweep("pbe");
}

/// `fields + t change`.
fn moved(f: &Fields, c: &Fields, t: f64) -> Fields {
    let (a, b) = (f.to_array(), c.to_array());
    Fields::from_array(std::array::from_fn(|k| a[k] + t * b[k]))
}

/// The second change of the partials (`second_change`, the `t^2` coefficient of the partials at
/// `fields + t change`) against the central difference of the directional derivative along the
/// same change, `(S(t) - S(-t)) / 4 t` with `S(t) = d partials(fields + t change) / dt` from
/// [`directional`], Richardson over `t` and `t / 2`. Cases: the unpolarized reference (`m = 0`,
/// every point at the corner, with and without a gradient), a reference whose `|m|` and `omega~`
/// sit in the small regimes, one at a floor, and generic points.
fn second_change_gate(name: &str, gate: f64) {
    let p = point(name, false);
    let cases: [(&str, Mu, Omega, f64); 7] = [
        ("m = 0, grad m = 0", Mu::Zero, Omega::NoGradM, gate),
        ("m = 0, no gradients", Mu::Zero, Omega::NoGradients, gate),
        ("m = 0, grad n = 0", Mu::Zero, Omega::NoGradN, gate),
        ("generic", Mu::Lin(0.05, 0.5), Omega::Free, gate),
        ("small |m|", Mu::Log(1e-5, 1e-2), Omega::Free, gate),
        (
            "small |m| and omega~",
            Mu::Log(1e-5, 1e-2),
            Omega::Small(1e-4, 1e-2),
            3e-5,
        ),
        (
            "below the floor of |m|",
            Mu::Log(1e-10, 1e-8),
            Omega::Free,
            1e-5,
        ),
    ];
    let mut rng = Rng(0x005E_C04D);
    let mut failures = vec![];
    for (label, mu, om, limit) in cases {
        let (mut worst, mut count, mut regimes) = (0f64, 0, BTreeMap::<String, usize>::new());
        for _ in 0..300 {
            let f = noncollinear(&mut rng, mu, om, (0.01, 3.));
            let shape = noncollinear(&mut rng, Mu::Lin(0., 0.4), Omega::Free, (f.n, f.n));
            let scale = 0.05 * rng.between(0.3, 1.) * if rng.uniform() < 0.5 { -1. } else { 1. };
            let c = moved(&Fields::from_array([0.; 16]), &shape, scale);
            // The local correlation switches branch at `r_s = 1` (`n = 3 / 4 pi`), where its
            // third derivative jumps: a stencil that straddles it is not smooth.
            let kink = 3. / (4. * std::f64::consts::PI);
            if (f.n + 0.4 * c.n - kink) * (f.n - 0.4 * c.n - kink) <= 0. {
                continue;
            }
            let Ok(analytic) = second_change(&p, &f, &c) else {
                continue;
            };
            let slope = |t: f64| directional(&p, &moved(&f, &c, t), &c).map(|(_, s)| s.to_array());
            let central = |h: f64| -> Option<[f64; 16]> {
                let (a, b) = (slope(h).ok()?, slope(-h).ok()?);
                Some(std::array::from_fn(|k| (a[k] - b[k]) / (4. * h)))
            };
            let (Some(fine), Some(mid), Some(coarse)) = (central(0.1), central(0.2), central(0.4))
            else {
                continue;
            };
            let reference = analytic.to_array();
            let size = reference.iter().fold(0f64, |s, v| s.max(v.abs()));
            if size == 0. {
                continue;
            }
            let miss = (0..16)
                .map(|k| (richardson(fine[k], mid[k], coarse[k]) - reference[k]).abs())
                .fold(0f64, f64::max)
                / size;
            *regimes
                .entry(format!(
                    "{:?}",
                    mandacaru_models::noncollinear_gga::regime_of(&p, &f).unwrap()
                ))
                .or_default() += 1;
            worst = worst.max(miss);
            count += 1;
        }
        println!("second change [{name}] {label}: worst {worst:.2e} over {count} points, regimes {regimes:?}");
        if !(count > 200 && worst < limit) {
            failures.push(format!("{label}: {worst:.3e} over {count}"));
        }
    }
    assert!(failures.is_empty(), "{name}: {failures:?}");
}

#[test]
fn second_change_against_the_directional_derivative_pbe() {
    second_change_gate("pbe", 1e-6);
}

#[test]
fn second_change_against_the_directional_derivative_lda() {
    second_change_gate("lda", 1e-6);
}

/// The sixth-order combination of central differences at `h`, `2 h` and `4 h`.
fn richardson(fine: f64, mid: f64, coarse: f64) -> f64 {
    let (first, second) = ((4. * fine - mid) / 3., (4. * mid - coarse) / 3.);
    (16. * first - second) / 15.
}

// ---- the collinear twin of the second change -------------------------------------------------

/// A series `[c0, c1, c2]` in the parameter of a curve.
type Series = [f64; 3];

fn series_mul(a: Series, b: Series) -> Series {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
    ]
}

fn series_dot(a: [Series; 3], b: [Series; 3]) -> Series {
    let mut s = [0.; 3];
    for i in 0..3 {
        let p = series_mul(a[i], b[i]);
        for k in 0..3 {
            s[k] += p[k];
        }
    }
    s
}

/// The `t^2` coefficient of the 16 partials of the unrestricted functional along the curve
/// `state + t change` of a collinear state (`m = s e`, same axis for the change): the point
/// function's own series ([`CollinearPoint::curve`]) chained through the spin densities and
/// gradients, with no frame, mixture or regime. Entries as in [`unrestricted`].
fn unrestricted_second(point: &Semilocal, state: &Collinear, change: &Collinear) -> [f64; 16] {
    let (f, c, e) = (&state.fields, &change.fields, state.axis);
    let line = |x: f64, dx: f64| -> Series { [x, dx, 0.] };
    let s = line(dot(f.m, e), dot(c.m, e));
    let n = line(f.n, c.n);
    let gs: [f64; 3] = std::array::from_fn(|i| dot(f.grad_m[i], e));
    let dgs: [f64; 3] = std::array::from_fn(|i| dot(c.grad_m[i], e));
    let half = |a: Series, b: Series, sign: f64| -> Series {
        std::array::from_fn(|k| (a[k] + sign * b[k]) / 2.)
    };
    let (up, dn) = (half(n, s, 1.), half(n, s, -1.));
    let gup: [Series; 3] =
        std::array::from_fn(|i| half(line(f.grad_n[i], c.grad_n[i]), line(gs[i], dgs[i]), 1.));
    let gdn: [Series; 3] =
        std::array::from_fn(|i| half(line(f.grad_n[i], c.grad_n[i]), line(gs[i], dgs[i]), -1.));
    let (ind_up, ind_dn) = (f64::from(up[0] >= 0.), f64::from(dn[0] >= 0.));
    let weighted = up[0].max(0.) + dn[0].max(0.) > WEIGHT_CUTOFF;
    let zero = [0.; 3];
    let sig = if weighted {
        [
            series_dot(gup, gup),
            series_dot(gup, gdn),
            series_dot(gdn, gdn),
        ]
    } else {
        [zero; 3]
    };
    let clamp = |x: Series, ind: f64| -> Series {
        if ind == 1. {
            x
        } else {
            zero
        }
    };
    let (_, p) = point
        .curve([clamp(up, ind_up), clamp(dn, ind_dn), sig[0], sig[1], sig[2]])
        .unwrap();
    let mut out = [0.; 16];
    let scaled = |x: Series, k: f64| -> Series { x.map(|v| v * k) };
    let sum = |a: Series, b: Series| -> Series { std::array::from_fn(|k| a[k] + b[k]) };
    let diff = |a: Series, b: Series| -> Series { std::array::from_fn(|k| a[k] - b[k]) };
    out[0] = (ind_up * p[0][2] + ind_dn * p[1][2]) / 2.;
    for a in 0..3 {
        out[1 + a] = e[a] * (ind_up * p[0][2] - ind_dn * p[1][2]) / 2.;
    }
    if weighted {
        for i in 0..3 {
            let phi_up = sum(
                scaled(series_mul(p[2], gup[i]), 2.),
                series_mul(p[3], gdn[i]),
            );
            let phi_dn = sum(
                scaled(series_mul(p[4], gdn[i]), 2.),
                series_mul(p[3], gup[i]),
            );
            out[4 + i] = sum(phi_up, phi_dn)[2] / 2.;
            for a in 0..3 {
                out[7 + 3 * i + a] = e[a] * diff(phi_up, phi_dn)[2] / 2.;
            }
        }
    }
    out
}

/// The second change of the layer against the unrestricted functional's own, for collinear
/// states and collinear changes along the same axis: signed `s`, nodes, small `|s|`.
fn collinear_second_gate(name: &str, limit: f64) {
    let p = point(name, false);
    let mut rng = Rng(0x0C01_11DE);
    let mut failures = vec![];
    for class in [0usize, 1, 2, 6] {
        let (mut worst, mut count) = (0f64, 0);
        for _ in 0..2000 {
            let state = collinear_sample(&mut rng, class);
            let up = rng.log_between(1e-3, 1.) * state.fields.n;
            let (dn_c, gscale) = (0.3 * rng.between(-1., 1.) * state.fields.n, 0.3);
            let change = collinear_state(
                up * rng.between(-1., 1.) * 0.2,
                dn_c,
                state
                    .fields
                    .grad_n
                    .map(|v| gscale * v * rng.between(-1., 1.)),
                state
                    .fields
                    .grad_n
                    .map(|v| gscale * v * rng.between(-1., 1.)),
                state.axis,
            );
            let Ok(layer) = second_change(&p, &state.fields, &change.fields) else {
                continue;
            };
            let reference = unrestricted_second(&p, &state, &change);
            let layer = layer.to_array();
            let size = reference.iter().fold(0f64, |s, v| s.max(v.abs()));
            if size == 0. || !size.is_finite() {
                continue;
            }
            let miss = (0..16)
                .map(|k| (layer[k] - reference[k]).abs())
                .fold(0f64, f64::max)
                / size;
            worst = worst.max(miss);
            count += 1;
        }
        println!(
            "collinear twin of the second change [{name}], {}: worst {worst:.2e} over {count} points",
            COLLINEAR_CLASSES[class]
        );
        if !(count > 1000 && worst < limit) {
            failures.push(format!(
                "{}: {worst:.3e} over {count}",
                COLLINEAR_CLASSES[class]
            ));
        }
    }
    assert!(failures.is_empty(), "{name}: {failures:?}");
}

#[test]
fn collinear_twin_of_the_second_change_pbe() {
    collinear_second_gate("pbe", 1e-9);
}

#[test]
fn collinear_twin_of_the_second_change_lda() {
    collinear_second_gate("lda", 1e-9);
}

/// A kernel applied to many changes at one reference takes the point function's Hessians once:
/// the replay returns the numbers of [`directional`] to the last bit, in every regime.
#[test]
fn the_replayed_directional_derivative_is_the_directional_derivative() {
    let mut rng = Rng(0x007E_91A7);
    for name in ["lda", "pbe"] {
        let p = point(name, false);
        let cases: [(Mu, Omega); 6] = [
            (Mu::Zero, Omega::NoGradients),
            (Mu::Zero, Omega::NoGradM),
            (Mu::Lin(0.05, 0.5), Omega::Free),
            (Mu::Log(1e-5, 1e-2), Omega::Free),
            (Mu::Log(1e-10, 1e-8), Omega::Small(1e-9, 1e-2)),
            (Mu::Lin(0.05, 0.5), Omega::NoGradN),
        ];
        let mut count = 0;
        for (mu, om) in cases {
            for _ in 0..200 {
                let f = noncollinear(&mut rng, mu, om, (0.01, 3.));
                let shape = noncollinear(&mut rng, Mu::Lin(0., 0.4), Omega::Free, (f.n, f.n));
                let change = moved(&Fields::from_array([0.; 16]), &shape, 0.1);
                let tape = record(&p, &f).unwrap();
                let (value, slope) = directional(&p, &f, &change).unwrap();
                let (replayed, replayed_slope) =
                    directional_replayed(&p, &tape, &f, &change).unwrap();
                assert_eq!(value.to_array(), replayed.to_array());
                assert_eq!(slope.to_array(), replayed_slope.to_array());
                count += 1;
            }
        }
        assert_eq!(count, 1200, "{name}");
    }
}

/// A random state in the band of the small-argument rules whose spin channels cross the hole
/// model's kink (`t = 1`) inside the rule's interval, with the interval along `mu` (`small_mu`) or
/// along `omega`.
fn kinked_state(rng: &mut Rng, small_mu: bool) -> Fields {
    use mandacaru_models::xc::hole_kink_gradient;
    loop {
        let (mu, om) = if small_mu {
            (Mu::Log(1e-3, 3e-2), Omega::Free)
        } else {
            (Mu::Lin(0.1, 0.5), Omega::Small(1e-3, 3e-2))
        };
        let f = noncollinear(rng, mu, om, (1e-2, 3.));
        let (mu_t, om_t) = scales(&f);
        let g = dot(f.grad_n, f.grad_n);
        let c: f64 = f.grad_m.iter().map(|r| dot(*r, *r)).sum();
        let w: [f64; 3] =
            std::array::from_fn(|a| (0..3).map(|i| f.grad_n[i] * f.grad_m[i][a]).sum());
        let omega = dot(w, w).sqrt();
        let (suu, sdd) = ((g + c) / 4. + omega / 2., (g + c) / 4. - omega / 2.);
        // the kink well inside the interval (within `0.8` of its half width): a kink at an end of
        // the interval is a jump of the kernel itself (the hole model's second derivative jumps
        // there), which no stencil across it can follow
        let n = f.n;
        let sign = |n_s: f64, s: f64| hole_kink_gradient(n_s.max(0.)).map(|k| s > k[0]);
        let crossing = if small_mu {
            let m = 0.8 * dot(f.m, f.m).sqrt();
            sign((n - m) / 2., suu) != sign((n + m) / 2., suu)
                || sign((n + m) / 2., sdd) != sign((n - m) / 2., sdd)
        } else {
            let (half, reach) = ((g + c) / 4., 0.8 * omega);
            let m = dot(f.m, f.m).sqrt();
            let (np, nm) = ((n + m) / 2., (n - m) / 2.);
            sign(np, half - reach / 2.) != sign(np, half + reach / 2.)
                || sign(nm, half - reach / 2.) != sign(nm, half + reach / 2.)
        };
        let band = if small_mu {
            mu_t <= om_t && mu_t < SERIES_BELOW && mu_t > 1e-3
        } else {
            om_t < SERIES_BELOW && om_t > 1e-3 && om_t < mu_t
        };
        if crossing && band {
            return f;
        }
    }
}

/// The hybrid's small-argument rules, applied to a state whose spin channel crosses the hole model's
/// kink inside the rule's interval, against the mixture quotient (exact where `mu` and `omega`
/// are not small): the rule is split at the kink, so the estimate of `d` is the quotient's (before
/// the split the canted H2 Fock of the hybrid missed the energy by 4e-8). PBE has no kink, and
/// its two estimates are the layer's own (`crossover_potential_step_pbe`).
#[test]
fn the_hybrid_rule_is_split_at_the_kink_of_the_hole_model() {
    let p = point("hse06", false);
    let mut rng = Rng(0x00C0_FFEE);
    let mut worst = [0.0f64; 2];
    for (slot, (small_mu, regime)) in [(true, Regime::SmallMu), (false, Regime::SmallOmega)]
        .into_iter()
        .enumerate()
    {
        for _ in 0..40 {
            let f = kinked_state(&mut rng, small_mu);
            let mixture = evaluate_with(&p, &f, Regime::Mixture).unwrap();
            let rule = evaluate_with(&p, &f, regime).unwrap();
            worst[slot] = worst[slot].max(step_between(&mixture, &rule));
        }
    }
    println!(
        "hybrid kink: worst potential step rule - mixture {:.2e} (small mu), {:.2e} (small omega) (gate 1e-9)",
        worst[0], worst[1]
    );
    assert!(worst[0].max(worst[1]) < 1e-9, "{worst:?}");
}

/// The kernel and the second change of the hybrid at a state whose spin channel crosses the hole
/// model's kink inside the rule's interval: the kink moves with the fields, so the derivative of
/// the split rule carries the kink's slope and series (two Newton steps of its equation). The
/// kernel is checked against the central difference of the potentials along a change
/// (Richardson over `t` and `t / 2`), the second change against `(K(t) - K(-t)) / 4 t` with `K(t)`
/// the kernel at `fields + t change`. A kink held fixed in the derivative (the first version of
/// this package) misses the second change of the magnetized-through-a-node row of the kernel gate
/// by `3e-6` of its scale.
#[test]
fn the_kernel_and_the_second_change_of_the_hybrid_follow_the_moving_kink() {
    let p = point("hse06", false);
    let mut rng = Rng(0x000B_10C4);
    let mut worst = [0.0f64; 4];
    for (slot, small_mu) in [true, false].into_iter().enumerate() {
        for _ in 0..40 {
            let f = kinked_state(&mut rng, small_mu);
            let shape = noncollinear(&mut rng, Mu::Lin(0., 0.4), Omega::Free, (f.n, f.n));
            let change = moved(&Fields::from_array([0.; 16]), &shape, 0.1);
            let potentials = |t: f64| evaluate(&p, &moved(&f, &change, t)).unwrap().to_array();
            let central = |t: f64| -> [f64; 16] {
                let (a, b) = (potentials(t), potentials(-t));
                std::array::from_fn(|k| (a[k] - b[k]) / (2. * t))
            };
            // the change moves `m` by about `1e-5 n` at `t = 1e-4` and the gradients by as much,
            // against the `omega~` of 1e-3 and above of the band: the steps keep every state in
            // its regime and on its side of a second kink (at `t = 1e-3` a state of the
            // small-`omega` band leaves it)
            let t = 2e-5;
            let (coarse, fine) = (central(t), central(0.5 * t));
            let fd: [f64; 16] = std::array::from_fn(|k| (4. * fine[k] - coarse[k]) / 3.);
            let kernel = directional(&p, &f, &change).unwrap().1.to_array();
            worst[2 * slot] = worst[2 * slot]
                .max(group_miss(&kernel[..4], &fd[..4]))
                .max(group_miss(&kernel[4..], &fd[4..]));
            let slope = |t: f64| {
                directional(&p, &moved(&f, &change, t), &change)
                    .unwrap()
                    .1
                    .to_array()
            };
            let second_estimate = |t: f64| -> [f64; 16] {
                let (a, b) = (slope(t), slope(-t));
                std::array::from_fn(|k| (a[k] - b[k]) / (4. * t))
            };
            let ts = 10. * t; // the kernel is analytic: a larger step, against its round-off
            let (coarse, fine) = (second_estimate(ts), second_estimate(0.5 * ts));
            let fd: [f64; 16] = std::array::from_fn(|k| (4. * fine[k] - coarse[k]) / 3.);
            let second = second_change(&p, &f, &change).unwrap().to_array();
            worst[2 * slot + 1] = worst[2 * slot + 1]
                .max(group_miss(&second[..4], &fd[..4]))
                .max(group_miss(&second[4..], &fd[4..]));
        }
    }
    println!(
        "hybrid kink, kernel and second change: small mu {:.2e}, {:.2e}; small omega {:.2e}, {:.2e} (gates 1e-7 and 1e-6)",
        worst[0], worst[1], worst[2], worst[3]
    );
    assert!(worst[0].max(worst[2]) < 1e-7, "kernel {worst:?}");
    assert!(worst[1].max(worst[3]) < 1e-6, "second change {worst:?}");
}
