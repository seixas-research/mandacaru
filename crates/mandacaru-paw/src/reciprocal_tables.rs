//! The radial functions of a PAW dataset in reciprocal space: what a plane-wave calculation
//! reads of a species.
//!
//! A radial function `f(r)` that multiplies a real harmonic `Y_lm` has the Fourier transform
//! `4 pi (-i)^l Y_lm(q) F_l(q)` with
//!
//! ```text
//! F_l(q) = 4 pi int f(r) j_l(q r) r^2 dr          (this module's `beta`)
//! ```
//!
//! and Parseval's relation reads `int f^2 r^2 dr = (1 / 8 pi^3) int F_l(q)^2 q^2 dq`. The factor
//! `4 pi` is in the table; the phase `(-i)^l` and the harmonic are the caller's.
//!
//! A [`ReciprocalTable`] holds `F_l` on a uniform wave-vector mesh with a cubic spline through
//! it, and the spectral weight above every node. The tables of a species ([`SpeciesTables`]) are
//! those of its projectors (the table the engine's matrices are defined on: raw or dual), of its
//! spin-orbit projectors and of its short-range local potential
//! `v_sr = v_local - v_lr(sigma)` (the split of [`crate::local_split`]), the part of the local
//! potential that a Gaussian-ion grid does not carry.
//!
//! The tables are radial dataset data and are built once in `f64` from the record, an outside
//! interface (the dataset file holds `f64`); a calculation reads them through
//! [`ReciprocalTable::evaluate`] in its own scalar. The weight above a wave vector is the
//! integral of the spectral density from that wave vector to the top of the table, never the
//! difference of two integrals; the Parseval defect of the whole table ([`ReciprocalTable::floor`])
//! says how far that is from the real-space norm (weight beyond the top of the table plus the
//! quadrature error), and a tolerance below it is [`Cutoff::Unresolved`], not a number.
use crate::{data::Species, invalid, local_split::short_range_potential};
use mandacaru_kernels::two_center::spherical_bessel;
use mandacaru_math::{spline::Cubic, Buffer, Context, Real, Result};
use std::f64::consts::PI;

/// The default top of a table (1/Bohr): 40 reaches a kinetic energy of 800 Ha.
pub const TABLE_TOP: f64 = 40.;
/// Points of the wave-vector mesh per oscillation of `j_l(q R)`, `R` the support of the function:
/// the cubic spline of `F_l` through them keeps its interpolation error near `1e-5` of the peak.
pub const POINTS_PER_OSCILLATION: f64 = 16.;
/// The largest angular momentum of a table: the series and upward recurrence of the Bessel
/// function in `mandacaru-kernels` are validated for `l <= 6`.
pub const MAX_L: usize = 6;
/// A function is zero beyond the last radius where it exceeds this fraction of its peak.
pub const SUPPORT_FLOOR: f64 = 1e-13;

/// The wave-vector mesh of a table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableOptions {
    /// The largest wave vector (1/Bohr).
    pub top: f64,
    /// Mesh points per oscillation of the Bessel kernel over the support of the function.
    pub oscillation: f64,
}
impl Default for TableOptions {
    fn default() -> Self {
        Self {
            top: TABLE_TOP,
            oscillation: POINTS_PER_OSCILLATION,
        }
    }
}

/// The smallest wave vector above which a function keeps less than a tolerance of its norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cutoff {
    /// The wave vector (1/Bohr).
    Resolved(f64),
    /// The tolerance is below the Parseval defect `floor` of the table: the table cannot tell.
    Unresolved { floor: f64 },
}
impl Cutoff {
    /// The wave vector, when resolved.
    pub fn wavevector(self) -> Option<f64> {
        match self {
            Self::Resolved(q) => Some(q),
            Self::Unresolved { .. } => None,
        }
    }
}

/// The kinetic energy (eV) of a plane wave of wave vector `q` (1/Bohr): `q^2 / 2` Hartree.
pub fn cutoff_energy_ev(q: f64) -> f64 {
    0.5 * q * q * mandacaru_math::units::HARTREE_TO_EV
}

/// `F_l(q) = 4 pi int f(r) j_l(q r) r^2 dr` of one radial function, on a uniform mesh.
#[derive(Debug)]
pub struct ReciprocalTable {
    l: usize,
    spline: Cubic,
    /// `tail[i]`: the integral of `F^2 q^2 / 8 pi^3` from node `i` to the top, over the norm.
    tail: Buffer<f64>,
    /// `peak[i]`: the largest `|F|` from node `i` to the top.
    peak: Buffer<f64>,
    norm: f64,
    support: f64,
}

/// Run `f(start, chunk)` over contiguous chunks of `out`, one per context thread.
fn parallel(ctx: &Context, out: &mut [f64], f: impl Fn(usize, &mut [f64]) + Sync) {
    let workers = ctx.width().max(1).min(out.len().max(1));
    if workers == 1 {
        f(0, out);
        return;
    }
    let chunk = out.len().div_ceil(workers);
    let f = &f;
    ctx.run(|| {
        mandacaru_kernels::runtime::run_tasks(
            out.chunks_mut(chunk)
                .enumerate()
                .map(|(i, part)| move || f(i * chunk, part)),
        );
    });
}

/// The trapezoid sum of `g` over the increasing nodes `r`.
fn trapezoid(r: &[f64], mut g: impl FnMut(usize) -> f64) -> f64 {
    let mut total = 0.;
    let mut left = g(0);
    for j in 1..r.len() {
        let right = g(j);
        total += 0.5 * (r[j] - r[j - 1]) * (left + right);
        left = right;
    }
    total
}

impl ReciprocalTable {
    /// The transform of `values` on the radial mesh `r` (increasing, nonnegative, at least four
    /// points), for the angular momentum `l`, on a mesh whose step resolves the Bessel kernel
    /// over the support of the function.
    pub fn transform(
        ctx: &Context,
        l: usize,
        r: &[f64],
        values: &[f64],
        options: &TableOptions,
    ) -> Result<Self> {
        if l > MAX_L {
            return Err(invalid(format!(
                "reciprocal tables are built for l <= {MAX_L}, not {l}"
            )));
        }
        let sane = options.top.is_finite()
            && options.top > 0.
            && options.oscillation.is_finite()
            && options.oscillation >= 4.;
        if !sane {
            return Err(invalid(
                "a reciprocal table needs a positive top and at least 4 points per oscillation",
            ));
        }
        mandacaru_math::radial::validate(r, values)?;
        let peak = values.iter().fold(0f64, |a, v| a.max(v.abs()));
        // The nodes that matter: the function is dropped beyond its last significant value.
        let last = values
            .iter()
            .rposition(|v| v.abs() > SUPPORT_FLOOR * peak)
            .unwrap_or(0);
        let used = (last + 2).min(r.len()).max(4);
        let (r, values) = (&r[..used], &values[..used]);
        let support = r[used - 1];
        let step = PI / (options.oscillation * support);
        let count = ((options.top / step).ceil() as usize).max(8) + 1;
        if count > 50_000_000 {
            return Err(invalid(format!(
                "a table to {} 1/Bohr of a function reaching {support} Bohr needs {count} points",
                options.top
            )));
        }
        let mut q = ctx.allocate::<f64>(count)?;
        let step = options.top / (count - 1) as f64;
        for (i, x) in q.as_mut_slice().iter_mut().enumerate() {
            *x = i as f64 * step;
        }
        let mut weighted = ctx.allocate::<f64>(used)?;
        for ((w, &v), &x) in weighted.as_mut_slice().iter_mut().zip(values).zip(r) {
            *w = v * (x * x);
        }
        let norm = trapezoid(r, |j| values[j] * values[j] * r[j] * r[j]);
        let mut beta = ctx.allocate::<f64>(count)?;
        let order = l as i32;
        let (qs, ws) = (q.as_slice(), weighted.as_slice());
        parallel(ctx, beta.as_mut_slice(), |start, part| {
            for (slot, &x) in part.iter_mut().zip(&qs[start..]) {
                *slot = 4. * PI * trapezoid(r, |j| spherical_bessel(order, x * r[j]) * ws[j]);
            }
        });
        let mut tail = ctx.allocate::<f64>(count)?;
        let mut peaks = ctx.allocate::<f64>(count)?;
        {
            let (b, qv) = (beta.as_slice(), q.as_slice());
            let density = |i: usize| b[i] * b[i] * qv[i] * qv[i] / (8. * PI * PI * PI);
            let (t, p) = (tail.as_mut_slice(), peaks.as_mut_slice());
            p[count - 1] = b[count - 1].abs();
            for i in (0..count - 1).rev() {
                t[i] = t[i + 1] + 0.5 * (qv[i + 1] - qv[i]) * (density(i) + density(i + 1));
                p[i] = p[i + 1].max(b[i].abs());
            }
            if norm > 0. {
                for v in t.iter_mut() {
                    *v /= norm;
                }
            }
        }
        Ok(Self {
            l,
            spline: Cubic::new(ctx, q, beta)?,
            tail,
            peak: peaks,
            norm,
            support,
        })
    }

    /// The angular momentum the table is a transform for.
    pub fn l(&self) -> usize {
        self.l
    }
    /// The wave-vector nodes (uniform, from 0).
    pub fn knots(&self) -> &[f64] {
        self.spline.knots.as_slice()
    }
    /// `F_l` at the nodes.
    pub fn values(&self) -> &[f64] {
        self.spline.values.as_slice()
    }
    /// The largest wave vector of the table.
    pub fn top(&self) -> f64 {
        let q = self.knots();
        q[q.len() - 1]
    }
    /// The step of the mesh.
    pub fn step(&self) -> f64 {
        self.top() / (self.knots().len() - 1) as f64
    }
    /// `int f^2 r^2 dr` of the function, the norm Parseval's relation is taken against.
    pub fn norm(&self) -> f64 {
        self.norm
    }
    /// The last radius (Bohr) at which the function is significant.
    pub fn support(&self) -> f64 {
        self.support
    }

    fn check(&self, q: f64) -> Result<()> {
        if !q.is_finite() || q < 0. || q > self.top() * (1. + 1e-12) {
            return Err(invalid(format!(
                "the wave vector {q} lies outside the table [0, {}]",
                self.top()
            )));
        }
        Ok(())
    }

    /// `F_l(q)` and its slope, from the cubic spline; a `q` outside the table raises.
    pub fn value_slope(&self, q: f64) -> Result<(f64, f64)> {
        self.check(q)?;
        Ok(self.spline.value_slope(q.min(self.top())))
    }
    /// `F_l(q)`; a `q` outside the table raises.
    pub fn at(&self, q: f64) -> Result<f64> {
        Ok(self.value_slope(q)?.0)
    }
    /// `F_l(q)` in the scalar of the calculation: the table is read once from `f64` and the value
    /// is rounded once to `T`.
    pub fn evaluate<T: Real>(&self, q: T) -> Result<T> {
        Ok(T::constant(self.at(q.report())?))
    }

    /// The fraction of the norm carried by wave vectors above `q`: the integral of the spectral
    /// density from `q` to the top of the table, over `int f^2 r^2 dr`; it never increases with
    /// `q` and is exactly zero at the top.
    pub fn weight_above(&self, q: f64) -> Result<f64> {
        self.check(q)?;
        let (tail, step) = (self.tail.as_slice(), self.step());
        let x = (q / step).min((tail.len() - 1) as f64);
        let i = (x.floor() as usize).min(tail.len() - 2);
        let t = x - i as f64;
        Ok(tail[i] * (1. - t) + tail[i + 1] * t)
    }
    /// The largest `|F_l|` at wave vectors from `q` on (the next node above `q`), relative to the
    /// largest over the whole table.
    pub fn amplitude_above(&self, q: f64) -> Result<f64> {
        self.check(q)?;
        let peak = self.peak.as_slice();
        let i = ((q / self.step()).ceil() as usize).min(peak.len() - 1);
        Ok(if peak[0] > 0. { peak[i] / peak[0] } else { 0. })
    }
    /// The Parseval defect of the table, `|1 - (1 / 8 pi^3) int F^2 q^2 dq / int f^2 r^2 dr|` over
    /// the mesh: what lies beyond the top of the table plus the quadrature error. A weight below
    /// it is not resolved.
    pub fn floor(&self) -> f64 {
        if self.norm > 0. {
            (1. - self.tail.as_slice()[0]).abs()
        } else {
            0.
        }
    }
    /// The smallest node above which less than `tolerance` of the norm is left, or
    /// [`Cutoff::Unresolved`] when `tolerance` is under the Parseval defect of the table.
    pub fn cutoff(&self, tolerance: f64) -> Result<Cutoff> {
        if !(tolerance.is_finite() && tolerance > 0.) {
            return Err(invalid("a cutoff tolerance must be positive"));
        }
        let floor = self.floor();
        if floor > tolerance {
            return Ok(Cutoff::Unresolved { floor });
        }
        let tail = self.tail.as_slice();
        let node = tail
            .iter()
            .position(|w| *w <= tolerance)
            .unwrap_or(tail.len() - 1);
        Ok(Cutoff::Resolved(node as f64 * self.step()))
    }
}

/// One projector table of a species: its angular momentum, its place among the radial functions
/// of the channel, and the transform.
#[derive(Debug)]
pub struct RadialTable {
    pub l: usize,
    pub index: usize,
    pub table: ReciprocalTable,
}

/// What a plane-wave calculation reads of a species in reciprocal space.
#[derive(Debug)]
pub struct SpeciesTables {
    /// The scalar projectors of the table the species was built on (raw or dual), channel by
    /// channel in the species' order.
    pub projectors: Vec<RadialTable>,
    /// The spin-orbit projectors of a fully relativistic species (empty otherwise).
    pub spin_orbit: Vec<RadialTable>,
    /// `4 pi int (v_local - v_lr) j_0(q r) r^2 dr`, the short-range local potential.
    pub local: ReciprocalTable,
    /// The Gaussian ion width (Bohr) the local split was taken at.
    pub sigma: f64,
}

impl SpeciesTables {
    /// The tables of `species` for the Gaussian ion width `sigma` (Bohr).
    pub fn new(
        ctx: &Context,
        species: &Species,
        sigma: f64,
        options: &TableOptions,
    ) -> Result<Self> {
        if !(sigma.is_finite() && sigma > 0.) {
            return Err(invalid("the Gaussian ion width must be positive"));
        }
        let mut projectors = Vec::new();
        for channel in &species.channels {
            for (index, p) in channel.projectors.iter().enumerate() {
                projectors.push(RadialTable {
                    l: channel.l,
                    index,
                    table: ReciprocalTable::transform(
                        ctx,
                        channel.l,
                        p.knots.as_slice(),
                        p.values.as_slice(),
                        options,
                    )?,
                });
            }
        }
        let mut spin_orbit = Vec::new();
        for channel in &species.spin_orbit {
            for (index, p) in channel.radials.iter().enumerate() {
                spin_orbit.push(RadialTable {
                    l: channel.l,
                    index,
                    table: ReciprocalTable::transform(
                        ctx,
                        channel.l,
                        p.knots.as_slice(),
                        p.values.as_slice(),
                        options,
                    )?,
                });
            }
        }
        let knots = species.ionic.knots.as_slice();
        let short = short_range_potential(
            species.ionic.values.as_slice(),
            species.charge,
            sigma,
            knots,
        )?;
        let local = ReciprocalTable::transform(ctx, 0, knots, &short, options)?;
        Ok(Self {
            projectors,
            spin_orbit,
            local,
            sigma,
        })
    }
}
