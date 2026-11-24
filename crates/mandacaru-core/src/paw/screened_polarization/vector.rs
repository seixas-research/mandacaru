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
//! - [`Polarization::evaluate_vector`]: `s = |m|` at every node, the local rotation of the
//!   crystal's grid functional (`periodic::spinor::exchange_correlation`), until the crystal takes
//!   the reduction layer (RD3.24 NC-6).
//! - [`Polarization::evaluate_vector_gradient`]: the molecule's noncollinear gradient functional
//!   (RD3.24 NC-3): the spin-scaled pair on the radial fields `(n_0, m, n_0', m')` through the
//!   reduction layer of `models::noncollinear_gga`, the very function the grid evaluates, with no
//!   spin axis and no frame. A collinear state is the two-spin polarization of
//!   [`Polarization::evaluate`] exactly, a sign change of `m(r)` inside the sphere included (the
//!   pointwise `|m|` swaps `n_+` and `n_-` where `m(r)` passes through zero, and is not
//!   differentiable there: the Au-Be HSE06 SCF stalled on those ridges, RD3.17b), and the energy
//!   depends on the state through `Q^a` alone, so the explicit operators are its whole derivative.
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
use super::{Exchange, Polarization};
use crate::{
    models::{
        noncollinear_gga::{self, CollinearPoint, Fields},
        xc::{exchange_hole_batch, exchange_hole_hessian_batch, hole_kink_gradient},
    },
    paw::{
        invalid,
        onecenter_radial::{gradient_first_edge, trapezoid},
    },
    Context, Result,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// `|m| <= MAGNETIZATION_FLOOR n_0` counts as no magnetization at a node.
const MAGNETIZATION_FLOOR: f64 = 1e-12;

/// What the non-collinear remainder adds to a screened hybrid's semilocal short-range term
/// (before the `-fraction` of the hybrid).
pub struct VectorTerms {
    /// `P`: zero for a density without magnetization.
    pub energy: f64,
    /// `F[max(n_0, 0)]`, the unpolarized short-range exchange of the sphere's total density
    /// (all-electron minus smooth plus the smooth core).
    pub unpolarized: f64,
    /// `O^0, O^1, O^2, O^3 = dP / dQ^a` (real, symmetric) in the projector layout.
    pub operators: [DMatrix<f64>; 4],
}

/// The radial fields of one density (all-electron or smooth) in the local frame and the clamp
/// indicators.
struct Local {
    /// `mhat_a(r)`.
    direction: [Vec<f64>; 3],
    /// `max((n_0 +- |m|) / 2, 0)` and the indicator of the unclamped branch.
    plus: (Vec<f64>, Vec<f64>),
    minus: (Vec<f64>, Vec<f64>),
    /// `max(n_0, 0)` and its indicator.
    total: (Vec<f64>, Vec<f64>),
}

/// The spin-scaled pair of the sphere's short-range exchange, `(F[2 n_up] + F[2 n_dn]) / 2` with
/// `sigma = 4 s_uu` and `4 s_dd`, as the collinear point function of the reduction layer
/// ([`noncollinear_gga`]). It depends on `(n_up, n_dn, s_uu, s_dd)` only and has the exact swap
/// symmetry the layer needs. The total `F[n_0]` of `P` is not part of it: it is evaluated on the
/// charge alone, as the spin-resolved pair is not defined for it.
struct SpinScaled<'a> {
    ctx: &'a Context,
    omega: f64,
}

impl SpinScaled<'_> {
    /// The hole function's `(rho, sigma)` pairs of the two spin channels at `x`.
    fn pairs(x: [f64; 5]) -> [f64; 4] {
        [2. * x[0], 4. * x[2].max(0.), 2. * x[1], 4. * x[4].max(0.)]
    }
}

impl CollinearPoint for SpinScaled<'_> {
    fn partials(&self, x: [f64; 5]) -> Result<(f64, [f64; 5])> {
        let hole = exchange_hole_batch(self.ctx, &Self::pairs(x), self.omega)?;
        let h = hole.as_slice();
        Ok((0.5 * (h[0] + h[3]), [h[1], h[4], 2. * h[2], 0., 2. * h[5]]))
    }

    fn hessian(&self, x: [f64; 5]) -> Result<(f64, [f64; 5], [[f64; 5]; 5])> {
        let hole = exchange_hole_hessian_batch(self.ctx, &Self::pairs(x), self.omega)?;
        // Per pair `(e, e_rho, e_sigma, e_rho_rho, e_rho_sigma, e_sigma_sigma)`; the two spin
        // channels do not couple.
        let (up, down) = (&hole.as_slice()[..6], &hole.as_slice()[6..12]);
        let mut second = [[0.; 5]; 5];
        for (channel, density, gradient) in [(up, 0, 2), (down, 1, 4)] {
            second[density][density] = 2. * channel[3];
            second[density][gradient] = 4. * channel[4];
            second[gradient][density] = 4. * channel[4];
            second[gradient][gradient] = 8. * channel[5];
        }
        Ok((
            0.5 * (up[0] + down[0]),
            [up[1], down[1], 2. * up[2], 0., 2. * down[2]],
            second,
        ))
    }

    /// The hole model's slope kink at `t = 1`, as on the grid: the sphere takes the very function
    /// of the grid, so its small-argument rules split at the same kinks.
    fn kink_gradient(&self, n: f64) -> Option<[f64; 3]> {
        hole_kink_gradient(n)
    }
}

impl Polarization {
    /// `S^a_t`: the sum of `q[(i, j)]` over the entries `(i, j)` of each pair table.
    fn table_sums(&self, q: &DMatrix<f64>) -> Vec<f64> {
        let mut sums = vec![0.; self.tables.len()];
        for e in &self.entries {
            sums[e.table] += q[(e.a, e.b)];
        }
        sums
    }

    /// The unclamped radial field `sum_t sums_t pair_t(r) / 4 pi`.
    fn field(&self, sums: &[f64], smooth: bool) -> Vec<f64> {
        let mut out = vec![0.; self.r.len()];
        for (sum, table) in sums.iter().zip(&self.tables) {
            let pair = if smooth { &table.ps } else { &table.ae };
            for (slot, value) in out.iter_mut().zip(pair) {
                *slot += sum * value / (4. * PI);
            }
        }
        out
    }

    /// The radial charge `n_0` (the core added to it) and magnetization `m_a`, unclamped.
    fn radial_fields(&self, sums: &[Vec<f64>; 4], smooth: bool) -> (Vec<f64>, [Vec<f64>; 3]) {
        let mut n0 = self.field(&sums[0], smooth);
        let added = if smooth {
            // The grid's smooth core is part of the charge, never of the magnetization.
            &self.smooth_core
        } else {
            &self.core_density
        };
        for (slot, core) in n0.iter_mut().zip(added) {
            *slot += core;
        }
        (
            n0,
            std::array::from_fn(|a| self.field(&sums[a + 1], smooth)),
        )
    }

    /// The local frame of the radial fields: `s = |m|` at every node.
    fn local(&self, sums: &[Vec<f64>; 4], smooth: bool) -> Local {
        let (n0, m) = self.radial_fields(sums, smooth);
        let nodes = n0.len();
        let mut magnitude = vec![0.; nodes];
        for k in 0..nodes {
            let norm = (m[0][k] * m[0][k] + m[1][k] * m[1][k] + m[2][k] * m[2][k]).sqrt();
            if norm > MAGNETIZATION_FLOOR * n0[k].max(0.) {
                magnitude[k] = norm;
            }
        }
        let direction = std::array::from_fn(|a| {
            (0..nodes)
                .map(|k| {
                    if magnitude[k] > 0. {
                        m[a][k] / magnitude[k]
                    } else {
                        0.
                    }
                })
                .collect()
        });
        let branch = |sign: f64| -> (Vec<f64>, Vec<f64>) {
            let raw: Vec<f64> = (0..nodes)
                .map(|k| (n0[k] + sign * magnitude[k]) / 2.)
                .collect();
            (
                raw.iter().map(|v| v.max(0.)).collect(),
                raw.iter().map(|v| f64::from(*v > 0.)).collect(),
            )
        };
        Local {
            direction,
            plus: branch(1.),
            minus: branch(-1.),
            total: (
                n0.iter().map(|v| v.max(0.)).collect(),
                n0.iter().map(|v| f64::from(*v > 0.)).collect(),
            ),
        }
    }

    /// `int r^2 [local * y + gradient * y'] dr` over the sphere, the slope being the one the
    /// density uses.
    fn response(&self, field: &Exchange, y: &[f64]) -> Result<f64> {
        let slope = gradient_first_edge(&self.r, y)?;
        let integrand: Vec<f64> = (0..self.inside)
            .map(|k| (field.local[k] * y[k] + field.gradient[k] * slope[k]) * self.r[k] * self.r[k])
            .collect();
        Ok(trapezoid(&self.r[..self.inside], &integrand))
    }

    fn check_components(&self, q: &[DMatrix<f64>; 4]) -> Result<()> {
        if q.iter().any(|m| m.shape() != (self.size, self.size)) {
            return Err(invalid(
                "a Pauli component of the projected density does not match the projector layout",
            ));
        }
        Ok(())
    }

    /// `P`, `F[n_0]` and `O^a = dP/dQ^a` for the real parts `q[a]` of the four Pauli components
    /// of the sphere's projected density (`Q^0 = Q_uu + Q_dd`, `Q^3 = Q_uu - Q_dd`, ...) in the
    /// local frame `s = |m|` (module docs).
    pub fn evaluate_vector(&self, ctx: &Context, q: &[DMatrix<f64>; 4]) -> Result<VectorTerms> {
        self.check_components(q)?;
        let sums: [Vec<f64>; 4] = std::array::from_fn(|a| self.table_sums(&q[a]));
        let mut energy = 0.;
        let mut unpolarized = 0.;
        let mut potentials = vec![vec![0.; self.tables.len()]; 4];
        for (smooth, sign) in [(false, 1.), (true, -1.)] {
            let local = self.local(&sums, smooth);
            let doubled = |n: &[f64]| n.iter().map(|v| 2. * v).collect::<Vec<_>>();
            let plus = self.exchange(ctx, &doubled(&local.plus.0))?;
            let minus = self.exchange(ctx, &doubled(&local.minus.0))?;
            let total = self.exchange(ctx, &local.total.0)?;
            energy += sign * (0.5 * (plus.energy + minus.energy) - total.energy);
            unpolarized += sign * total.energy;
            for (t, table) in self.tables.iter().enumerate() {
                let pair = if smooth { &table.ps } else { &table.ae };
                let weighted = |indicator: &[f64], direction: Option<&[f64]>| -> Vec<f64> {
                    (0..self.r.len())
                        .map(|k| indicator[k] * direction.map_or(1., |d| d[k]) * pair[k])
                        .collect()
                };
                let charge = [
                    (0.5, &plus, &local.plus.1),
                    (0.5, &minus, &local.minus.1),
                    (-1., &total, &local.total.1),
                ];
                for (weight, field, indicator) in charge {
                    potentials[0][t] +=
                        sign * weight * self.response(field, &weighted(indicator, None))?;
                }
                for a in 0..3 {
                    let direction = Some(local.direction[a].as_slice());
                    let up = self.response(&plus, &weighted(&local.plus.1, direction))?;
                    let down = self.response(&minus, &weighted(&local.minus.1, direction))?;
                    potentials[a + 1][t] += sign * 0.5 * (up - down);
                }
            }
        }
        let matrix = |values: &[f64]| {
            let mut out = DMatrix::zeros(self.size, self.size);
            for e in &self.entries {
                out[(e.a, e.b)] = values[e.table];
            }
            out
        };
        let core_energy = if self.has_core {
            self.exchange(ctx, &self.core_density)?.energy
        } else {
            0.
        };
        Ok(VectorTerms {
            energy,
            unpolarized: unpolarized - core_energy,
            operators: std::array::from_fn(|a| matrix(&potentials[a])),
        })
    }

    /// `P`, `F[max(n_0, 0)]` and `O^a = dP / dQ^a` of the molecule's noncollinear gradient
    /// functional (module docs): the spin-scaled pair of the short-range exchange on the radial
    /// charge `n_0` and magnetization `m`, with their radial slopes `n_0'` and `m'`, through the
    /// reduction layer ([`noncollinear_gga`]) that the grid takes, so the sphere and the grid are one
    /// function of `(n, m, grad n, grad m)`. It has no spin axis and no frame: a collinear
    /// density is [`Self::evaluate`] exactly, a sign change of `m(r)` inside the sphere included, and
    /// the energy depends on the state through `Q^a` alone, so the explicit operators are the whole
    /// derivative.
    pub fn evaluate_vector_gradient(
        &self,
        ctx: &Context,
        q: &[DMatrix<f64>; 4],
    ) -> Result<VectorTerms> {
        self.check_components(q)?;
        let sums: [Vec<f64>; 4] = std::array::from_fn(|a| self.table_sums(&q[a]));
        let point = SpinScaled {
            ctx,
            omega: self.omega,
        };
        let nodes = self.inside;
        let (mut energy, mut unpolarized) = (0., 0.);
        let mut potentials = vec![vec![0.; self.tables.len()]; 4];
        for (smooth, sign) in [(false, 1.), (true, -1.)] {
            let (n0, m) = self.radial_fields(&sums, smooth);
            let slope_n = gradient_first_edge(&self.r, &n0)?;
            let slope_m: [Vec<f64>; 3] = [
                gradient_first_edge(&self.r, &m[0])?,
                gradient_first_edge(&self.r, &m[1])?,
                gradient_first_edge(&self.r, &m[2])?,
            ];
            // `partial[0]` and `partial[a + 1]` are the derivatives of the energy density with
            // respect to `n_0` and `m_a`, `flux` those with respect to their radial slopes.
            let mut partial = vec![vec![0.; nodes]; 4];
            let mut flux = vec![vec![0.; nodes]; 4];
            let mut density = vec![0.; nodes];
            // The nodes are independent: on the context's workers, the partials back in node order.
            let outs = ctx.map_independent(nodes, |k| {
                let fields = Fields {
                    n: n0[k],
                    m: [m[0][k], m[1][k], m[2][k]],
                    grad_n: [slope_n[k], 0., 0.],
                    grad_m: [
                        [slope_m[0][k], slope_m[1][k], slope_m[2][k]],
                        [0.; 3],
                        [0.; 3],
                    ],
                };
                noncollinear_gga::evaluate(&point, &fields)
            })?;
            for (k, out) in outs.iter().enumerate() {
                density[k] = out.energy * 4. * PI * self.r[k] * self.r[k];
                partial[0][k] = out.n;
                flux[0][k] = out.flux_n[0];
                for a in 0..3 {
                    partial[a + 1][k] = out.m[a];
                    flux[a + 1][k] = out.flux_m[0][a];
                }
            }
            // The total `F[max(n_0, 0)]` is unclamped in `n_0` (clamped only at the density floor).
            let clamped: Vec<f64> = n0.iter().map(|v| v.max(0.)).collect();
            let indicator: Vec<f64> = n0.iter().map(|v| f64::from(*v > 0.)).collect();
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
                    let integrand: Vec<f64> = (0..nodes)
                        .map(|k| {
                            (partial[a][k] * pair[k] + flux[a][k] * slope[k])
                                * self.r[k]
                                * self.r[k]
                        })
                        .collect();
                    channel[t] += sign * trapezoid(&self.r[..nodes], &integrand);
                }
                let weighted: Vec<f64> =
                    (0..self.r.len()).map(|k| indicator[k] * pair[k]).collect();
                potentials[0][t] -= sign * self.response(&total, &weighted)?;
            }
        }
        let matrix = |values: &[f64]| {
            let mut out = DMatrix::zeros(self.size, self.size);
            for e in &self.entries {
                out[(e.a, e.b)] = values[e.table];
            }
            out
        };
        let core_energy = if self.has_core {
            self.exchange(ctx, &self.core_density)?.energy
        } else {
            0.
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
    pub fn magnetization_ratio(&self, q: &[DMatrix<f64>; 4]) -> Result<f64> {
        self.check_components(q)?;
        let n0 = self.field(&self.table_sums(&q[0]), false);
        let m: [Vec<f64>; 3] =
            std::array::from_fn(|a| self.field(&self.table_sums(&q[a + 1]), false));
        let nodes = &self.r[..self.inside];
        let weight = |f: &dyn Fn(usize) -> f64| {
            let integrand: Vec<f64> = (0..self.inside)
                .map(|k| f(k) * self.r[k] * self.r[k])
                .collect();
            trapezoid(nodes, &integrand)
        };
        let moment = weight(&|k| (m[0][k].powi(2) + m[1][k].powi(2) + m[2][k].powi(2)).sqrt());
        let charge = weight(&|k| n0[k].max(0.));
        Ok(if moment == 0. {
            0.
        } else if charge > 0. {
            moment / charge
        } else {
            f64::INFINITY
        })
    }
}
