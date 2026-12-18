//! The first and second change of the exact sphere potential along a density change
//! ([`SphereXc`]): the operator `V(D + t dD)` of a collinear sphere as a series in `t`,
//! `V + t V' + t^2 V2`, with `V'` the action of the kernel ([`super::Hessian`]) on `dD` and `V2`
//! half the third derivative of the energy contracted twice with `dD`. The excited-state
//! gradient of a molecule needs `V2` (the third-order term of the Lagrangian); the response
//! kernel needs `V'` without assembling the Hessian.
//!
//! The partials of the point function along the curve `values(t)` come from
//! [`GridReal::point_curve`], the same call the grid's own second change makes
//! (`xc_kernel::second_change`), so the sphere's series is the grid's expression on the sphere's
//! nodes: the fluxes are `2 f_uu grad n_u + f_ud grad n_d` (and the mirror), each factor a series
//! in `t` and the gradients linear in it.
use super::{Side, SphereXc, NODE_PIECES};
use crate::invalid;
use mandacaru_math::{Context, Real, Result};
use mandacaru_models::{grid_xc::GridReal, xc::Scalar};
use nalgebra::DMatrix;

/// `V'` and `V2` of a collinear sphere along a density change, one real symmetric matrix per spin
/// channel (`p x p`, the projector layout of [`super::Evaluation`]).
pub struct OperatorSeries<S = f64> {
    /// The change of the operator per unit `t`: the kernel acting on `dD`.
    pub first: Vec<DMatrix<S>>,
    /// The `t^2` coefficient: half the second change of the operator.
    pub second: Vec<DMatrix<S>>,
}

/// The sum and the product of two series to second order, `c0 + c1 t + c2 t^2`.
fn add<S: Real>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn mul<S: Real>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
    ]
}

impl<S: GridReal + Scalar> SphereXc<S> {
    /// The [`OperatorSeries`] at the two spin densities `d = [D_up, D_dn]` along `delta`
    /// (`p x p` real symmetric matrices, the projector layout). The densities of an unpolarized
    /// reference are both half the charge. Without `second` only the first order is formed (the
    /// second matrices stay zero). A point where a spin density is clamped has no
    /// response (its potential is zero), as in [`Self::hessian`].
    pub fn operator_series(
        &self,
        ctx: &Context,
        d: &[DMatrix<S>; 2],
        delta: &[DMatrix<S>; 2],
        second: bool,
    ) -> Result<OperatorSeries<S>> {
        let p = self.projectors();
        if d.iter().chain(delta).any(|m| m.shape() != (p, p)) {
            return Err(invalid(
                "a sphere density matrix is p x p, one per spin channel",
            ));
        }
        let orders = if second { 2 } else { 1 };
        let mut first = vec![DMatrix::<S>::zeros(p, p); 2];
        let mut twice = vec![DMatrix::<S>::zeros(p, p); 2];
        for (side, sign) in self.sides.iter().zip([S::ONE, -S::ONE]) {
            let nodes = self.r.len();
            let width = nodes.div_ceil(NODE_PIECES).max(1);
            let pieces = ctx.run(|| {
                mandacaru_kernels::runtime::region(|scope| {
                    for start in (0..nodes).step_by(width) {
                        let range = start..(start + width).min(nodes);
                        scope.spawn(move || self.series_nodes(side, d, delta, orders, range));
                    }
                })
            });
            for piece in pieces {
                let (f, s) = piece?;
                for spin in 0..2 {
                    first[spin] += f[spin].map(|x| sign * x);
                    twice[spin] += s[spin].map(|x| sign * x);
                }
            }
        }
        Ok(OperatorSeries {
            first,
            second: twice,
        })
    }

    #[allow(clippy::type_complexity)]
    fn series_nodes(
        &self,
        side: &Side<S>,
        d: &[DMatrix<S>; 2],
        delta: &[DMatrix<S>; 2],
        orders: usize,
        range: std::ops::Range<usize>,
    ) -> Result<(Vec<DMatrix<S>>, Vec<DMatrix<S>>)> {
        let p = self.projectors();
        let n = self.directions.len();
        let gga = self.kind.gradient();
        let (zero, half, two) = (
            S::ZERO,
            <S as Real>::constant(0.5),
            <S as Real>::constant(2.),
        );
        let mut first = vec![DMatrix::<S>::zeros(p, p); 2];
        let mut second = vec![DMatrix::<S>::zeros(p, p); 2];
        let mut phi = DMatrix::<S>::zeros(n, p);
        let mut grad = [
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
        ];
        for k in range {
            let radius = self.r[k];
            if self.shell[k] == zero {
                continue;
            }
            for j in 0..n {
                let u = self.directions[j];
                for a in 0..p {
                    let y = self.harmonic[j][a];
                    let value = side.radial[a][k];
                    phi[(j, a)] = value * y;
                    let (radial_slope, over_r) = (side.slope[a][k] * y, value / radius);
                    for c in 0..3 {
                        grad[c][(j, a)] = radial_slope * u[c] + over_r * self.tangent[j][a][c];
                    }
                }
            }
            // The density, its change and their gradients of each spin at the directions of this
            // node (the frozen core is in the density and not in the change).
            let mut density = [vec![zero; n], vec![zero; n]];
            let mut change = [vec![zero; n], vec![zero; n]];
            let mut slope = [vec![[zero; 3]; n], vec![[zero; 3]; n]];
            let mut dslope = [vec![[zero; 3]; n], vec![[zero; 3]; n]];
            for s in 0..2 {
                let m = &phi * &d[s];
                let dm = &phi * &delta[s];
                for j in 0..n {
                    let (mut value, mut dvalue) = (zero, zero);
                    let (mut vector, mut dvector) = ([zero; 3], [zero; 3]);
                    for a in 0..p {
                        let (weight, dweight) = (m[(j, a)], dm[(j, a)]);
                        value += weight * phi[(j, a)];
                        dvalue += dweight * phi[(j, a)];
                        for c in 0..3 {
                            vector[c] += two * weight * grad[c][(j, a)];
                            dvector[c] += two * dweight * grad[c][(j, a)];
                        }
                    }
                    density[s][j] = value + half * side.core[k];
                    change[s][j] = dvalue;
                    for c in 0..3 {
                        slope[s][j][c] =
                            vector[c] + half * side.core_slope[k] * self.directions[j][c];
                        dslope[s][j][c] = dvector[c];
                    }
                }
            }
            // The potential's series: per direction the weight of `phi phi` (`weight`) and the flux
            // dotted with the gradient (`field`), each at the orders 1 and 2.
            let mut weight = [
                [vec![zero; n], vec![zero; n]],
                [vec![zero; n], vec![zero; n]],
            ];
            let mut field = [
                [DMatrix::<S>::zeros(n, p), DMatrix::<S>::zeros(n, p)],
                [DMatrix::<S>::zeros(n, p), DMatrix::<S>::zeros(n, p)],
            ];
            for j in 0..n {
                if density[0][j] < zero || density[1][j] < zero {
                    continue;
                }
                let w = self.weights[j] * self.shell[k];
                let mut sigma = [[zero; 3]; 3];
                let mut gs = [[[zero; 3]; 3]; 2];
                if gga {
                    for c in 0..3 {
                        let u = [slope[0][j][c], dslope[0][j][c], zero];
                        let dn = [slope[1][j][c], dslope[1][j][c], zero];
                        gs[0][c] = u;
                        gs[1][c] = dn;
                        sigma[0] = add(sigma[0], mul(u, u));
                        sigma[1] = add(sigma[1], mul(u, dn));
                        sigma[2] = add(sigma[2], mul(dn, dn));
                    }
                }
                let (_, f) = S::point_curve(
                    self.kind,
                    [
                        [density[0][j], change[0][j], zero],
                        [density[1][j], change[1][j], zero],
                        sigma[0],
                        sigma[1],
                        sigma[2],
                    ],
                    self.relativistic,
                )?;
                for order in 0..orders {
                    let t = order + 1;
                    for s in 0..2 {
                        weight[order][s][j] = w * f[s][t];
                        if !gga {
                            continue;
                        }
                        // flux_s = 2 f_ss grad n_s + f_ud grad n_other, the series of each
                        // product to order t (the gradients are linear in `t`).
                        let (own, other) = ([2, 4][s], 3);
                        let product = |f: [S; 3], g: [S; 3]| -> S {
                            if t == 1 {
                                f[1] * g[0] + f[0] * g[1]
                            } else {
                                f[2] * g[0] + f[1] * g[1]
                            }
                        };
                        let mut vector = [zero; 3];
                        for c in 0..3 {
                            vector[c] =
                                two * product(f[own], gs[s][c]) + product(f[other], gs[1 - s][c]);
                        }
                        for a in 0..p {
                            let mut value = zero;
                            for c in 0..3 {
                                value += vector[c] * grad[c][(j, a)];
                            }
                            field[order][s][(j, a)] = w * value;
                        }
                    }
                }
            }
            for order in 0..orders {
                for s in 0..2 {
                    let mut scaled = phi.clone();
                    for j in 0..n {
                        for a in 0..p {
                            scaled[(j, a)] *= weight[order][s][j];
                        }
                    }
                    let mut v = phi.transpose() * scaled;
                    if gga {
                        let cross = phi.transpose() * &field[order][s];
                        v += &cross + cross.transpose();
                    }
                    if order == 0 {
                        first[s] += v;
                    } else {
                        second[s] += v;
                    }
                }
            }
        }
        Ok((first, second))
    }
}
