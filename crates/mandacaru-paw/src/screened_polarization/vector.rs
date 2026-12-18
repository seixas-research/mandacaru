//! The non-collinear remainder of the spheres' semilocal short-range exchange.
//!
//! A magnetic spinor sphere has a vector magnetization `m = (n_1, n_2, n_3)` in every sphere,
//! not a pair of spin densities. The sphere term is the AE-minus-smooth difference of the
//! functional the grid uses:
//!
//! ```text
//! P = (F[2 n_+] + F[2 n_-]) / 2 - F[n_0],    n_pm = max((n_0 +- s) / 2, 0),    n_0 -> max(n_0, 0)
//! ```
//!
//! [`Polarization::evaluate_vector_gradient`] is the noncollinear gradient functional of the
//! molecule and the crystal grid: the spin-scaled pair on the radial fields
//! `(n_0, m, n_0', m')` through the reduction layer of `models::noncollinear_gga`, the very
//! function the grid evaluates, with no spin axis and no frame. A collinear state is the two-spin
//! polarization of [`Polarization::evaluate`] exactly, a sign change of `m(r)` inside the sphere
//! included (a pointwise `|m|` would swap `n_+` and `n_-` where `m(r)` passes through zero and is
//! not differentiable there: the Au-Be HSE06 SCF stalled on those ridges), and the energy
//! depends on the state through `Q^a` alone, so the explicit operators are its whole derivative.
//!
//! The total in the third term is the UNCLAMPED `n_0` (clamped only at the density floor), so that
//! the potential below is the exact derivative of this energy also where a `n_pm` clamp is active.
//! The inputs are the four Pauli components `Q^a` of the projected density (`a = 0` charge,
//! `1..3` the magnetization), real parts, in the projector layout: `n_a(r) = sum_t S^a_t pair_t(r) /
//! 4 pi` with `S^a_t` the sum of `Q^a[i, j]` over the entries of table `t`, exactly as the
//! collinear [`Polarization::evaluate`] builds a spin density.
//!
//! The operators `O^a = dP / dQ^a` carry the same product-table slope as the density does (the
//! tables' own `d_ae` and `d_ps`, linear in the pair like the slope of the density), which makes
//! the operator the derivative of the discrete energy to round-off. In the local frame `mhat = m /
//! |m|` is zero where `|m| <= 1e-12 n_0`, and `|m|` itself is zeroed there, so a density without
//! magnetization has `n_+ = n_- = n_0 / 2` and `P = 0`, `O = 0` exactly. The lift to the `2p x
//! 2p` spinor operator is in `periodic::screened_onecenter`.
use super::{lit, Exchange, Polarization};
use crate::{invalid, onecenter_radial::gradient_first_edge, onecenter_radial::trapezoid};
use mandacaru_math::{Context, Result};
use mandacaru_models::{
    noncollinear_gga, noncollinear_gga::CollinearPoint, noncollinear_gga::Fields,
    noncollinear_gga::PointReal, xc::exchange_hole_hessian_replaced_batch,
    xc::exchange_hole_replaced_batch, xc::hole_kink_gradient,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// What the non-collinear remainder adds to a screened hybrid's semilocal short-range term
/// (before the `-fraction` of the hybrid).
pub struct VectorTerms<R: mandacaru_math::Real = f64> {
    /// `P`: zero for a density without magnetization.
    pub energy: R,
    /// `F[max(n_0, 0)]`, the unpolarized short-range exchange of the sphere's total density
    /// (all-electron minus smooth plus the smooth core).
    pub unpolarized: R,
    /// `O^0, O^1, O^2, O^3 = dP / dQ^a` (real, symmetric) in the projector layout.
    pub operators: [DMatrix<R>; 4],
}

/// The spin-scaled pair of the sphere's short-range exchange, `(F[2 n_up] + F[2 n_dn]) / 2` with
/// `sigma = 4 s_uu` and `4 s_dd`, as the collinear point function of the reduction layer
/// ([`noncollinear_gga`]). It depends on `(n_up, n_dn, s_uu, s_dd)` only and has the exact swap
/// symmetry the layer needs. The total `F[n_0]` of `P` is not part of it: it is evaluated on the
/// charge alone, as the spin-resolved pair is not defined for it.
struct SpinScaled<'a, R> {
    ctx: &'a Context,
    omega: f64,
    replacement: f64,
    scalar: std::marker::PhantomData<R>,
}

impl<R: PointReal> SpinScaled<'_, R> {
    /// The hole function's `(rho, sigma)` pairs of the two spin channels at `x`.
    fn pairs(x: [R; 5]) -> [R; 4] {
        let floor = |v: R| nalgebra::RealField::max(v, R::ZERO);
        [
            lit::<R>(2.) * x[0],
            lit::<R>(4.) * floor(x[2]),
            lit::<R>(2.) * x[1],
            lit::<R>(4.) * floor(x[4]),
        ]
    }
}

impl<R: PointReal> CollinearPoint<R> for SpinScaled<'_, R> {
    fn partials(&self, x: [R; 5]) -> Result<(R, [R; 5])> {
        let hole =
            exchange_hole_replaced_batch(self.ctx, &Self::pairs(x), self.omega, self.replacement)?;
        let h = hole.as_slice();
        Ok((
            lit::<R>(0.5) * (h[0] + h[3]),
            [
                h[1],
                h[4],
                lit::<R>(2.) * h[2],
                R::ZERO,
                lit::<R>(2.) * h[5],
            ],
        ))
    }

    fn hessian(&self, x: [R; 5]) -> Result<(R, [R; 5], [[R; 5]; 5])> {
        let hole = exchange_hole_hessian_replaced_batch(
            self.ctx,
            &Self::pairs(x),
            self.omega,
            self.replacement,
        )?;
        // Per pair `(e, e_rho, e_sigma, e_rho_rho, e_rho_sigma, e_sigma_sigma)`; the two spin
        // channels do not couple.
        let (up, down) = (&hole.as_slice()[..6], &hole.as_slice()[6..12]);
        let mut second = [[R::ZERO; 5]; 5];
        for (channel, density, gradient) in [(up, 0, 2), (down, 1, 4)] {
            second[density][density] = lit::<R>(2.) * channel[3];
            second[density][gradient] = lit::<R>(4.) * channel[4];
            second[gradient][density] = lit::<R>(4.) * channel[4];
            second[gradient][gradient] = lit::<R>(8.) * channel[5];
        }
        Ok((
            lit::<R>(0.5) * (up[0] + down[0]),
            [
                up[1],
                down[1],
                lit::<R>(2.) * up[2],
                R::ZERO,
                lit::<R>(2.) * down[2],
            ],
            second,
        ))
    }

    /// The hole model's slope kink at `t = 1`, as on the grid: the sphere takes the very function
    /// of the grid, so its small-argument rules split at the same kinks.
    fn kink_gradient(&self, n: R) -> Option<[R; 3]> {
        hole_kink_gradient(n)
    }
}

impl Polarization {
    /// `S^a_t`: the sum of `q[(i, j)]` over the entries `(i, j)` of each pair table.
    fn table_sums<R: PointReal>(&self, q: &DMatrix<R>) -> Vec<R> {
        let mut sums = vec![R::ZERO; self.tables.len()];
        for e in &self.entries {
            sums[e.table] += q[(e.a, e.b)];
        }
        sums
    }

    /// The unclamped radial field `sum_t sums_t pair_t(r) / 4 pi`.
    fn field<R: PointReal>(&self, sums: &[R], smooth: bool) -> Vec<R> {
        let mut out = vec![R::ZERO; self.r.len()];
        for (sum, table) in sums.iter().zip(&self.tables) {
            let pair = if smooth { &table.ps } else { &table.ae };
            for (slot, value) in out.iter_mut().zip(pair) {
                *slot += *sum * lit::<R>(*value) / lit::<R>(4. * PI);
            }
        }
        out
    }

    /// The radial charge `n_0` (the core added to it) and magnetization `m_a`, unclamped.
    fn radial_fields<R: PointReal>(
        &self,
        sums: &[Vec<R>; 4],
        smooth: bool,
    ) -> (Vec<R>, [Vec<R>; 3]) {
        let mut n0 = self.field(&sums[0], smooth);
        let added = if smooth {
            // The grid's smooth core is part of the charge, never of the magnetization.
            &self.smooth_core
        } else {
            &self.core_density
        };
        for (slot, core) in n0.iter_mut().zip(added) {
            *slot += lit::<R>(*core);
        }
        (
            n0,
            std::array::from_fn(|a| self.field(&sums[a + 1], smooth)),
        )
    }

    /// `int r^2 [local * y + gradient * y'] dr` over the sphere, the slope being the one the
    /// density uses.
    fn response<R: PointReal>(&self, field: &Exchange<R>, y: &[R]) -> Result<R> {
        let slope = gradient_first_edge(&self.r, y)?;
        let integrand: Vec<R> = (0..self.inside)
            .map(|k| {
                let r = lit::<R>(self.r[k]);
                (field.local[k] * y[k] + field.gradient[k] * slope[k]) * r * r
            })
            .collect();
        Ok(trapezoid(&self.r[..self.inside], &integrand))
    }

    fn check_components<R: PointReal>(&self, q: &[DMatrix<R>; 4]) -> Result<()> {
        if q.iter().any(|m| m.shape() != (self.size, self.size)) {
            return Err(invalid(
                "a Pauli component of the projected density does not match the projector layout",
            ));
        }
        Ok(())
    }

    /// `P`, `F[max(n_0, 0)]` and `O^a = dP / dQ^a` of the molecule's noncollinear gradient
    /// functional (module docs): the spin-scaled pair of the short-range exchange on the radial
    /// charge `n_0` and magnetization `m`, with their radial slopes `n_0'` and `m'`, through the
    /// reduction layer ([`noncollinear_gga`]) that the grid takes, so the sphere and the grid are one
    /// function of `(n, m, grad n, grad m)`. It has no spin axis and no frame: a collinear
    /// density is [`Self::evaluate`] exactly, a sign change of `m(r)` inside the sphere included, and
    /// the energy depends on the state through `Q^a` alone, so the explicit operators are the whole
    /// derivative.
    pub fn evaluate_vector_gradient<R: PointReal>(
        &self,
        ctx: &Context,
        q: &[DMatrix<R>; 4],
    ) -> Result<VectorTerms<R>> {
        self.check_components(q)?;
        let sums: [Vec<R>; 4] = std::array::from_fn(|a| self.table_sums(&q[a]));
        let point = SpinScaled::<R> {
            ctx,
            omega: self.omega,
            replacement: self.replacement,
            scalar: std::marker::PhantomData,
        };
        let nodes = self.inside;
        let zero = R::ZERO;
        let (mut energy, mut unpolarized) = (zero, zero);
        let mut potentials = vec![vec![zero; self.tables.len()]; 4];
        for (smooth, sign) in [(false, R::ONE), (true, -R::ONE)] {
            let (n0, m) = self.radial_fields(&sums, smooth);
            let slope_n = gradient_first_edge(&self.r, &n0)?;
            let slope_m: [Vec<R>; 3] = [
                gradient_first_edge(&self.r, &m[0])?,
                gradient_first_edge(&self.r, &m[1])?,
                gradient_first_edge(&self.r, &m[2])?,
            ];
            // `partial[0]` and `partial[a + 1]` are the derivatives of the energy density with
            // respect to `n_0` and `m_a`, `flux` those with respect to their radial slopes.
            let mut partial = vec![vec![zero; nodes]; 4];
            let mut flux = vec![vec![zero; nodes]; 4];
            let mut density = vec![zero; nodes];
            // The nodes are independent: on the context's workers, the partials back in node order.
            let outs = ctx.map_independent(nodes, |k| {
                let fields = Fields {
                    n: n0[k],
                    m: [m[0][k], m[1][k], m[2][k]],
                    grad_n: [slope_n[k], zero, zero],
                    grad_m: [
                        [slope_m[0][k], slope_m[1][k], slope_m[2][k]],
                        [zero; 3],
                        [zero; 3],
                    ],
                };
                noncollinear_gga::evaluate(&point, &fields)
            })?;
            for (k, out) in outs.iter().enumerate() {
                let r = lit::<R>(self.r[k]);
                density[k] = out.energy * lit::<R>(4.) * lit::<R>(PI) * r * r;
                partial[0][k] = out.n;
                flux[0][k] = out.flux_n[0];
                for a in 0..3 {
                    partial[a + 1][k] = out.m[a];
                    flux[a + 1][k] = out.flux_m[0][a];
                }
            }
            // The total `F[max(n_0, 0)]` is unclamped in `n_0` (clamped only at the density floor).
            let clamped: Vec<R> = n0
                .iter()
                .map(|v| nalgebra::RealField::max(*v, zero))
                .collect();
            let indicator: Vec<R> = n0
                .iter()
                .map(|v| if *v > zero { R::ONE } else { zero })
                .collect();
            let total = self.exchange(ctx, &clamped)?;
            energy += sign * (trapezoid(&self.r[..nodes], &density) - total.energy);
            unpolarized += sign * total.energy;
            for (t, table) in self.tables.iter().enumerate() {
                let (pair, slope) = if smooth {
                    (&table.ps, &table.d_ps)
                } else {
                    (&table.ae, &table.d_ae)
                };
                for (a, channel) in potentials.iter_mut().enumerate() {
                    let integrand: Vec<R> = (0..nodes)
                        .map(|k| {
                            let r = lit::<R>(self.r[k]);
                            (partial[a][k] * lit::<R>(pair[k]) + flux[a][k] * lit::<R>(slope[k]))
                                * r
                                * r
                        })
                        .collect();
                    channel[t] += sign * trapezoid(&self.r[..nodes], &integrand);
                }
                let weighted: Vec<R> = (0..self.r.len())
                    .map(|k| indicator[k] * lit::<R>(pair[k]))
                    .collect();
                potentials[0][t] -= sign * self.response(&total, &weighted)?;
            }
        }
        let matrix = |values: &[R]| {
            let mut out = DMatrix::<R>::zeros(self.size, self.size);
            for e in &self.entries {
                out[(e.a, e.b)] = values[e.table];
            }
            out
        };
        let core_energy = if self.has_core {
            let core: Vec<R> = self.core_density.iter().map(|v| lit::<R>(*v)).collect();
            self.exchange(ctx, &core)?.energy
        } else {
            zero
        };
        Ok(VectorTerms {
            energy,
            unpolarized: unpolarized - core_energy,
            operators: std::array::from_fn(|a| matrix(&potentials[a])),
        })
    }

    /// The spherical-average magnetization of the sphere relative to its charge,
    /// `int r^2 |m| dr / int r^2 n_0 dr` on the all-electron density, from the real parts of the
    /// Pauli components. It is zero (to round-off) for a time-reversal-symmetric density, whatever
    /// the cross-spin blocks `Q_ud` hold: the cross block carries the spin-orbit mixing, not a
    /// moment.
    pub fn magnetization_ratio<R: PointReal>(&self, q: &[DMatrix<R>; 4]) -> Result<f64> {
        self.check_components(q)?;
        let zero = R::ZERO;
        let n0 = self.field(&self.table_sums(&q[0]), false);
        let m: [Vec<R>; 3] =
            std::array::from_fn(|a| self.field(&self.table_sums(&q[a + 1]), false));
        let nodes = &self.r[..self.inside];
        let weight = |f: &dyn Fn(usize) -> R| {
            let integrand: Vec<R> = (0..self.inside)
                .map(|k| {
                    let r = lit::<R>(self.r[k]);
                    f(k) * r * r
                })
                .collect();
            trapezoid(nodes, &integrand)
        };
        let moment = weight(&|k| {
            mandacaru_math::Real::root(m[0][k] * m[0][k] + m[1][k] * m[1][k] + m[2][k] * m[2][k])
        });
        let charge = weight(&|k| nalgebra::RealField::max(n0[k], zero));
        Ok(if moment == zero {
            0.
        } else if charge > zero {
            mandacaru_math::Real::report(moment / charge)
        } else {
            f64::INFINITY
        })
    }
}
