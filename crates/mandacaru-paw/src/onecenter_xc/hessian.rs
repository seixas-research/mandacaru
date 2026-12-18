//! The second derivative of the exact sphere energy ([`SphereXc`]) in the density matrices: the
//! kernel the response of a crystal or a molecule needs where the energy's first derivative is
//! the potential [`SphereXc::evaluate`] returns.
//!
//! The energy is `E = sum_points w f(n_u, n_d, s_uu, s_ud, s_dd)` of the densities
//! `n_s = phi^T D_s phi + core / 2` and the contractions `s_st = grad n_s . grad n_t` of their
//! gradients. A variation `dD_s` changes the densities by `dn_s = B . dD_s` with the pair function
//! `B_ab = phi_a phi_b` (and `grad B_ab = phi_a grad phi_b + phi_b grad phi_a`), so
//!
//! `d2E = sum w [ dx . H dx + f_suu 2 grad dn_u . grad dn_u + f_sud 2 grad dn_u . grad dn_d + ... ]`
//!
//! with `dx = (dn_u, dn_d, ds_uu, ds_ud, ds_dd)` the first variations of the five variables, `H`
//! the point function's second partials (analytic: [`point_hessian`], the same expression as the
//! potential, forward over forward) and `f` its first partials. The potential of
//! [`SphereXc::evaluate`] is the derivative of this energy on the same radial nodes and angular
//! rule, so the kernel returned here is the exact derivative of that potential.
use super::{Side, SphereXc, NODE_PIECES};
use crate::invalid;
use mandacaru_math::{Context, Real, Result};
use mandacaru_models::xc::{point_hessian_as, Scalar};
use nalgebra::DMatrix;

/// `d2E / dD^s_ab dD^t_cd` of a sphere in the spin blocks `uu`, `ud` and `dd`, each `p^2 x p^2` with
/// the pair `(a, b)` at row `a * p + b` (every ordered pair: the energy depends on `D_ab` and
/// `D_ba` through the symmetric product `phi_a phi_b`, so the rows of `(a, b)` and `(b, a)` are
/// equal). The `du` block is the transpose of `ud`.
pub struct Hessian<S = f64> {
    pub uu: DMatrix<S>,
    pub ud: DMatrix<S>,
    pub dd: DMatrix<S>,
}

impl<S: Real> Hessian<S> {
    /// The second derivative in the spin-summed matrix `D` of an unpolarized sphere (both spins at
    /// `D / 2`): `1/4 (uu + ud + du + dd)`.
    pub fn charge(&self) -> DMatrix<S> {
        (&self.uu + &self.ud + self.ud.transpose() + &self.dd)
            .map(|x| <S as Real>::constant(0.25) * x)
    }
}

/// The position of the pair `(a, b)` (in either order) among the `p (p + 1) / 2` pairs `a <= b`,
/// row by row.
fn pair_index(p: usize, a: usize, b: usize) -> usize {
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    a * p - a * a.saturating_sub(1) / 2 + (b - a)
}

impl<S: Real + Scalar> SphereXc<S> {
    /// The [`Hessian`] at the density matrices `d` (one real symmetric `p x p` matrix per spin
    /// channel; a single matrix is the spin-summed density of an unpolarized sphere, split in two
    /// halves). Every sum and product is in the scalar `S`.
    pub fn hessian(&self, ctx: &Context, d: &[DMatrix<S>]) -> Result<Hessian<S>> {
        let p = self.projectors();
        if d.is_empty() || d.len() > 2 || d.iter().any(|m| m.shape() != (p, p)) {
            return Err(invalid(
                "a sphere density matrix is p x p, one per spin channel",
            ));
        }
        let half = <S as Real>::constant(0.5);
        let split: Vec<DMatrix<S>> = if d.len() == 1 {
            vec![d[0].map(|x| half * x); 2]
        } else {
            d.to_vec()
        };
        let pairs = p * (p + 1) / 2;
        let mut total = DMatrix::<S>::zeros(2 * pairs, 2 * pairs);
        for (side, sign) in self.sides.iter().zip([S::ONE, -S::ONE]) {
            let nodes = self.r.len();
            let width = nodes.div_ceil(NODE_PIECES).max(1);
            let split = &split;
            let pieces = ctx.run(|| {
                mandacaru_kernels::runtime::region(|scope| {
                    for start in (0..nodes).step_by(width) {
                        let range = start..(start + width).min(nodes);
                        scope.spawn(move || self.hessian_nodes(side, split, range));
                    }
                })
            });
            for piece in pieces {
                total += piece?.map(|x| sign * x);
            }
        }
        // The pair rows, expanded to every ordered `(a, b)`.
        let expand = |block: nalgebra::DMatrixView<S>| {
            DMatrix::from_fn(p * p, p * p, |i, j| {
                block[(pair_index(p, i / p, i % p), pair_index(p, j / p, j % p))]
            })
        };
        Ok(Hessian {
            uu: expand(total.view((0, 0), (pairs, pairs))),
            ud: expand(total.view((0, pairs), (pairs, pairs))),
            dd: expand(total.view((pairs, pairs), (pairs, pairs))),
        })
    }

    fn hessian_nodes(
        &self,
        side: &Side<S>,
        d: &[DMatrix<S>],
        range: std::ops::Range<usize>,
    ) -> Result<DMatrix<S>> {
        let p = self.projectors();
        let n = self.directions.len();
        let gga = self.kind.gradient();
        let pairs = p * (p + 1) / 2;
        let (zero, half, two) = (
            S::ZERO,
            <S as Real>::constant(0.5),
            <S as Real>::constant(2.),
        );
        let mut total = DMatrix::<S>::zeros(2 * pairs, 2 * pairs);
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
            // The densities and gradients of each spin, as the potential forms them.
            let mut density = [vec![zero; n], vec![zero; n]];
            let mut slope = [vec![[zero; 3]; n], vec![[zero; 3]; n]];
            for s in 0..2 {
                let m = &phi * &d[s];
                for j in 0..n {
                    let mut value = zero;
                    let mut vector = [zero; 3];
                    for a in 0..p {
                        let weight = m[(j, a)];
                        value += weight * phi[(j, a)];
                        for c in 0..3 {
                            vector[c] += two * weight * grad[c][(j, a)];
                        }
                    }
                    density[s][j] = value + half * side.core[k];
                    for c in 0..3 {
                        slope[s][j][c] =
                            vector[c] + half * side.core_slope[k] * self.directions[j][c];
                    }
                }
            }
            // The pair functions and their gradients at the directions of this node.
            let mut pair = DMatrix::<S>::zeros(n, pairs);
            let mut pair_grad = [
                DMatrix::<S>::zeros(n, pairs),
                DMatrix::<S>::zeros(n, pairs),
                DMatrix::<S>::zeros(n, pairs),
            ];
            let mut m = 0;
            for a in 0..p {
                for b in a..p {
                    for j in 0..n {
                        pair[(j, m)] = phi[(j, a)] * phi[(j, b)];
                        for c in 0..3 {
                            pair_grad[c][(j, m)] =
                                phi[(j, a)] * grad[c][(j, b)] + phi[(j, b)] * grad[c][(j, a)];
                        }
                    }
                    m += 1;
                }
            }
            // The first variations of the five variables for a change of each spin's pair, one
            // `n x 2 pairs` matrix per variable: `[u pairs | d pairs]`. A spin whose density is
            // clamped at the point has no response there (its potential is zero).
            let mut x: Vec<DMatrix<S>> =
                (0..5).map(|_| DMatrix::<S>::zeros(n, 2 * pairs)).collect();
            let mut h = vec![[[zero; 5]; 5]; n];
            let mut f = vec![[zero; 5]; n];
            let mut w = vec![zero; n];
            for j in 0..n {
                let mut up = density[0][j];
                let mut down = density[1][j];
                let live = [up >= zero, down >= zero];
                if up < zero {
                    up = zero;
                }
                if down < zero {
                    down = zero;
                }
                let dot = |a: [S; 3], b: [S; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                let (gu, gd) = (slope[0][j], slope[1][j]);
                let (suu, sud, sdd) = if gga {
                    (dot(gu, gu), dot(gu, gd), dot(gd, gd))
                } else {
                    (zero, zero, zero)
                };
                let (_, partials, hessian) =
                    point_hessian_as(self.kind, [up, down, suu, sud, sdd], self.relativistic)?;
                h[j] = hessian;
                f[j] = partials;
                w[j] = self.weights[j] * self.shell[k];
                for mm in 0..pairs {
                    let b = pair[(j, mm)];
                    let gb = [
                        pair_grad[0][(j, mm)],
                        pair_grad[1][(j, mm)],
                        pair_grad[2][(j, mm)],
                    ];
                    if live[0] {
                        x[0][(j, mm)] = b;
                        if gga {
                            x[2][(j, mm)] = two * dot(gu, gb);
                            x[3][(j, mm)] = dot(gd, gb);
                        }
                    }
                    if live[1] {
                        x[1][(j, pairs + mm)] = b;
                        if gga {
                            x[4][(j, pairs + mm)] = two * dot(gd, gb);
                            x[3][(j, pairs + mm)] = dot(gu, gb);
                        }
                    }
                }
                if !live[0] || !live[1] {
                    // A clamped spin carries no potential: no second-order response either.
                    h[j] = [[zero; 5]; 5];
                    f[j] = [zero; 5];
                }
            }
            // `sum_ij x_i^T diag(w h_ij) x_j` and the second variation of the contractions.
            let used = if gga { 5 } else { 2 };
            for i in 0..used {
                let mut y = DMatrix::<S>::zeros(n, 2 * pairs);
                for jv in 0..used {
                    for j in 0..n {
                        let weight = w[j] * h[j][i][jv];
                        if weight != zero {
                            for c in 0..2 * pairs {
                                y[(j, c)] += weight * x[jv][(j, c)];
                            }
                        }
                    }
                }
                total += x[i].transpose() * y;
            }
            if gga {
                for c in 0..3 {
                    for (first, second, which, scale) in [
                        (0usize, 0usize, 2usize, two),
                        (0, 1, 3, S::ONE),
                        (1, 0, 3, S::ONE),
                        (1, 1, 4, two),
                    ] {
                        let mut scaled = pair_grad[c].clone();
                        for j in 0..n {
                            let weight = w[j] * f[j][which] * scale;
                            for mm in 0..pairs {
                                scaled[(j, mm)] *= weight;
                            }
                        }
                        let block = pair_grad[c].transpose() * scaled;
                        let mut view =
                            total.view_mut((first * pairs, second * pairs), (pairs, pairs));
                        view += block;
                    }
                }
            }
        }
        Ok(total)
    }
}
