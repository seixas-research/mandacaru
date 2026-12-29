//! The rVV10 nonlocal correlation along a curve of the density, `D + t C`, to second order in `t`:
//! the point fields (the slopes `dE/dn` and `dE/dsigma`, the energy per unit weight) and the
//! pair-distance force of the discrete pair sum of [`super::nonlocal`], as truncated Taylor
//! series. The excited-state gradient reads the first and the second derivative of the exact
//! discrete energy's nuclear derivative along the transition and the relaxed difference density,
//! so every quantity here is the t-derivative of the same expressions [`super::nonlocal::evaluate`]
//! and [`super::nonlocal::pair_forces`] sum (no second formula for the energy).
use super::engine::Engine;
use super::kernel::XcFieldSet;
use super::nonlocal::SOURCE_FLOOR;
use mandacaru_math::{gemm::real_product, Real};
use mandacaru_models::{
    grid_xc::GridReal,
    nonlocal::{beta, Options},
};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::f64::consts::PI;

/// `a0 + a1 t + a2 t^2`.
#[derive(Clone, Copy)]
pub(crate) struct Ser<R>(pub(crate) [R; 3]);

impl<R: Real> Ser<R> {
    pub(crate) fn constant(value: R) -> Self {
        Self([value, R::ZERO, R::ZERO])
    }
    pub(crate) fn scale(self, k: R) -> Self {
        Self(self.0.map(|v| v * k))
    }
    pub(crate) fn inverse(self) -> Self {
        let i0 = R::ONE / self.0[0];
        let i1 = -self.0[1] * i0 * i0;
        let i2 = -(self.0[1] * i1 + self.0[2] * i0) * i0;
        Self([i0, i1, i2])
    }
    fn power(self, p: f64) -> Self {
        let [a0, a1, a2] = self.0;
        let f = a0.powf(R::constant(p));
        let d1 = R::constant(p) * f / a0;
        let d2 = R::constant(p * (p - 1.)) * f / (a0 * a0);
        Self([f, d1 * a1, d1 * a2 + R::constant(0.5) * d2 * a1 * a1])
    }
    fn exp(self) -> Self {
        let [a0, a1, a2] = self.0;
        let e = a0.exp();
        Self([e, e * a1, e * (a2 + R::constant(0.5) * a1 * a1)])
    }
    /// `exp(a) - 1`, accurate for a small `a0`.
    fn exp_m1(self) -> Self {
        let [a0, a1, a2] = self.0;
        let e = a0.exp();
        Self([a0.exp_m1(), e * a1, e * (a2 + R::constant(0.5) * a1 * a1)])
    }
}

impl<R: Real> std::ops::Add for Ser<R> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
}
impl<R: Real> std::ops::Sub for Ser<R> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
}
impl<R: Real> std::ops::Neg for Ser<R> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0.map(|v| -v))
    }
}
impl<R: Real> std::ops::Mul for Ser<R> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let (a, b) = (self.0, o.0);
        Self([
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
        ])
    }
}
impl<R: Real> std::ops::Div for Ser<R> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, o: Self) -> Self {
        self * o.inverse()
    }
}
impl<R: Real> std::ops::AddAssign for Ser<R> {
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}
impl<R: Real> std::ops::SubAssign for Ser<R> {
    fn sub_assign(&mut self, o: Self) {
        *self = *self - o;
    }
}

/// [`super::nonlocal`]'s saturation `h(q)` and `dh/dq` on a series.
fn saturation<R: Real>(q: Ser<R>, cut: f64) -> (Ser<R>, Ser<R>) {
    let cut_s = R::constant(cut);
    if q.0[0] >= R::constant(2. * cut) {
        return (Ser::constant(cut_s), Ser::constant(R::ZERO));
    }
    let x = q.scale(R::ONE / cut_s);
    let zero = Ser::constant(R::ZERO);
    let (mut sum, mut slope, mut power) = (zero, zero, Ser::constant(R::ONE));
    for m in 1..=12 {
        slope += power;
        power = power * x;
        sum += power.scale(R::ONE / R::constant(m as f64));
    }
    let damping = (-sum).exp();
    ((-sum).exp_m1().scale(-cut_s), damping * slope)
}

/// The local quantities of [`super::nonlocal::locals`] along the curve.
pub(crate) struct Local<R> {
    pub(crate) t: Ser<R>,
    pub(crate) h: Ser<R>,
    pub(crate) dh_dn: Ser<R>,
    pub(crate) dh_ds: Ser<R>,
    pub(crate) dt_dn: Ser<R>,
}

pub(crate) fn local<R: Real>(n: Ser<R>, sigma: Ser<R>, b: f64) -> Local<R> {
    let options = Options {
        b,
        ..Default::default()
    };
    let kappa_scale = R::constant(b * 1.5 * PI * (9. * PI).powf(-1. / 6.));
    let c = R::constant(options.c);
    let kappa = n.power(1. / 6.).scale(kappa_scale);
    let density_squared = n * n;
    let ratio = sigma / density_squared;
    let gap2 = (ratio * ratio).scale(c);
    let omega = (gap2 + n.scale(R::constant(4. * PI / 3.))).power(0.5);
    let q = omega / kappa;
    let dq_dn = ((gap2 / n).scale(R::constant(-4.)) + Ser::constant(R::constant(4. * PI / 3.)))
        / (omega * kappa).scale(R::constant(2.))
        - q.scale(R::ONE / R::constant(6.)) / n;
    let dq_ds = if R::TOLERANCE_UNIT > R::ZERO {
        (ratio / (omega * kappa) / density_squared).scale(c)
    } else {
        (sigma / (density_squared * density_squared * omega * kappa)).scale(c)
    };
    let (h, dh) = saturation(q, options.q_cut);
    let t = n * kappa.power(-1.5);
    Local {
        t,
        h,
        dh_dn: dh * dq_dn,
        dh_ds: dh * dq_ds,
        dt_dn: (t / n).scale(R::constant(0.75)),
    }
}

/// The nonlocal correlation along `D + t C` (`D` the ground spin densities, `C` a change of the
/// total density): the point fields at `t = 0`, their first and second derivatives (`d^2/dt^2`),
/// and the pair-distance force of the atoms (`3 * atoms`) the same three ways.
pub struct NonlocalCurve<R> {
    pub ground: XcFieldSet<R>,
    pub first: XcFieldSet<R>,
    pub second: XcFieldSet<R>,
    pub force: Vec<R>,
    pub force_first: Vec<R>,
    pub force_second: Vec<R>,
}

/// [`NonlocalCurve`] of the rVV10 correlation (`b`) on the points of `engine`, about the AO spin
/// densities `ground` (one standing for two equal spins, or two), along the change `change` of
/// the total density matrix (AO basis).
pub fn nonlocal_curve<R: GridReal>(
    engine: &Engine<R>,
    b: f64,
    ground: &[DMatrix<R>],
    change: &DMatrix<R>,
) -> NonlocalCurve<R> {
    let count = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let two = R::constant(2.);
    let (_, total, gradient, sigma) = engine.nonlocal_terms(b, ground);
    let c = real_product(change, &engine.phi);
    let dn: Vec<R> = (0..count)
        .map(|g| c.column(g).dot(&engine.phi.column(g)))
        .collect();
    let dgradient: [Vec<R>; 3] = std::array::from_fn(|a| {
        (0..count)
            .map(|g| two * c.column(g).dot(&engine.dphi[a].column(g)))
            .collect()
    });
    let mut owner = vec![0usize; count];
    for (index, a) in engine.grid.atoms.iter().enumerate() {
        for slot in owner
            .iter_mut()
            .skip(a.first)
            .take(a.radial.len() * a.angular)
        {
            *slot = index;
        }
    }
    let cutoff = R::WEIGHT_CUTOFF;
    let active: Vec<usize> = (0..count).filter(|&g| total[g] > cutoff).collect();
    let n_series = |g: usize| Ser([total[g], dn[g], R::ZERO]);
    let slope_series = |a: usize, g: usize| Ser([gradient[a][g], dgradient[a][g], R::ZERO]);
    let sigma_series = |g: usize| {
        let cross: R = (0..3).map(|a| gradient[a][g] * dgradient[a][g]).sum();
        let square: R = (0..3).map(|a| dgradient[a][g] * dgradient[a][g]).sum();
        Ser([sigma[g], two * cross, square])
    };
    let locals: Vec<Local<R>> = active
        .iter()
        .map(|&g| local(n_series(g), sigma_series(g), b))
        .collect();
    // The sources: `w T`, `h` and the position, as series (`t` of the ground state decides which
    // sources the sum keeps, as in the energy).
    let source: Vec<(Ser<R>, Ser<R>, [R; 3])> = active
        .iter()
        .zip(&locals)
        .map(|(&g, l)| {
            (
                l.t.scale(engine.grid.weight[g]),
                l.h,
                engine.grid.points[g].map(R::constant),
            )
        })
        .collect();
    let kept: Vec<usize> = (0..source.len())
        .filter(|&k| source[k].0 .0[0] > R::constant(SOURCE_FLOOR))
        .collect();
    let zero = Ser::constant(R::ZERO);
    let sums: Vec<[Ser<R>; 5]> = source
        .par_iter()
        .map(|&(_, hi, pi)| {
            let (mut f, mut g, mut s) = (zero, zero, [zero; 3]);
            for &j in &kept {
                let (wt, hj, pj) = source[j];
                let d = [pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]];
                let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let one = Ser::constant(R::ONE);
                let d1 = hi.scale(x) + one;
                let d2 = hj.scale(x) + one;
                let d3 = (hi + hj).scale(x) + Ser::constant(two);
                let d12 = d1 * d2;
                let k = (d12 * d3).inverse();
                let k2 = k * k;
                f += wt * k;
                g -= (wt * k2 * (d2 * d3 + d12)).scale(x);
                // dK/d(R^2) = -K^2 (h_i d2 d3 + h_j d1 d3 + (h_i + h_j) d1 d2)
                let slope = -(k2 * (hi * d2 * d3 + hj * d1 * d3 + (hi + hj) * d12));
                let w = wt * slope;
                for a in 0..3 {
                    s[a] += w.scale(d[a]);
                }
            }
            [f, g, s[0], s[1], s[2]]
        })
        .collect();
    let correction = R::constant(beta(b));
    let three_halves = R::constant(1.5);
    let mut energy = vec![zero; count];
    let mut scalar = vec![zero; count];
    let mut slope = vec![zero; count];
    let mut force = vec![[zero; 3]; atoms];
    for (k, &g) in active.iter().enumerate() {
        let l = &locals[k];
        let [f, gs, s0, s1, s2] = sums[k];
        energy[g] = n_series(g).scale(correction) - (l.t * f).scale(three_halves);
        scalar[g] =
            Ser::constant(correction) - (f * l.dt_dn + l.t * gs * l.dh_dn).scale(three_halves);
        slope[g] = -(l.t * gs * l.dh_ds).scale(three_halves);
        let weighted = source[k].0.scale(R::constant(-3.));
        for (a, s) in [s0, s1, s2].into_iter().enumerate() {
            force[owner[g]][a] += weighted * s;
        }
    }
    let coefficient = |series: &[Ser<R>], order: usize| -> Vec<R> {
        series
            .iter()
            .map(|s| if order == 2 { two * s.0[2] } else { s.0[order] })
            .collect()
    };
    let flux = |order: usize| -> [Vec<R>; 3] {
        std::array::from_fn(|a| {
            (0..count)
                .map(|g| {
                    if total[g] <= cutoff {
                        return R::ZERO;
                    }
                    let product = slope[g] * slope_series(a, g);
                    if order == 2 {
                        two * two * product.0[2]
                    } else {
                        two * product.0[order]
                    }
                })
                .collect()
        })
    };
    let fields = |order: usize| -> XcFieldSet<R> {
        let scalar = coefficient(&scalar, order);
        let vector = flux(order);
        XcFieldSet {
            scalar: [scalar.clone(), scalar],
            vector: [vector.clone(), vector],
            kinetic: [vec![], vec![]],
            energy: coefficient(&energy, order),
        }
    };
    let forces = |order: usize| -> Vec<R> {
        let mut out = Vec::with_capacity(3 * atoms);
        for f in &force {
            for s in f {
                out.push(if order == 2 { two * s.0[2] } else { s.0[order] });
            }
        }
        out
    };
    NonlocalCurve {
        ground: fields(0),
        first: fields(1),
        second: fields(2),
        force: forces(0),
        force_first: forces(1),
        force_second: forces(2),
    }
}
