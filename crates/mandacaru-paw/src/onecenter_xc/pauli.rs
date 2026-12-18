//! The exact exchange-correlation of a sphere on the four Pauli channels `(n, m_x, m_y, m_z)` of a
//! spinor density.
//!
//! The sphere's densities are built exactly as the collinear evaluator builds them (the partial
//! waves, the angular rule, the frozen core in the charge), one real symmetric `p x p` matrix per
//! channel; the energy density and its sixteen partials at each point are the models crate's own
//! noncollinear gradient reduction ([`noncollinear_gga::evaluate`], reached through
//! [`GridReal::noncollinear_point`]): the rotation to the local spin frame, the clamps and the
//! gradient reduction are the grid's, not a copy. For a collinear magnetization this is the
//! spin-polarized evaluation of [`SphereXc::evaluate`] with `n_up,dn = (n +- m_z) / 2`.
use super::{Side, SphereXc, NODE_PIECES};
use crate::invalid;
use mandacaru_math::{Accumulator, Context, Real, Result};
use mandacaru_models::{
    grid_xc::GridReal,
    noncollinear_gga::{Fields, Semilocal as Reduction},
    xc::Scalar,
};

/// Which derivative of the point function the node loop takes along a change of the channels
/// (none: the value and the first partials at the density itself).
#[derive(Clone, Copy)]
enum Order {
    /// The partials' slope along the change: the kernel acting on it.
    First,
    /// The `t^2` coefficient of the partials along the change: half the second change.
    Second,
}

/// `V'` and `V2` of the four Pauli channels along a density change: the kernel acting on it and
/// half its second change (the [`super::OperatorSeries`] of a spinor sphere).
pub struct PauliSeries<S = f64> {
    pub first: [DMatrix<S>; 4],
    pub second: [DMatrix<S>; 4],
}
use nalgebra::DMatrix;

/// What the node loop does with the point function's Hessian tape ([`GridReal::noncollinear_record`]),
/// the expensive part of a first change: the tape depends on the density alone, not on the change.
#[derive(Clone, Copy)]
enum Tapes<'a, S> {
    /// Record it at every point and drop it.
    Drop,
    /// Record it at every point and hand it back ([`PauliTapes`]).
    Keep,
    /// Replay the tapes of this side kept earlier, `[node][direction]`.
    Replay(&'a [Vec<Vec<S>>]),
}

/// The Hessian tapes of the noncollinear reduction at every point of both sides of a sphere at one
/// density: `[side][node][direction]`. The first change of the operators along any change of the
/// same density replays them ([`SphereXc::pauli_first_with`]), so a response that applies the
/// kernel hundreds of times records them once.
pub struct PauliTapes<S = f64>([Vec<Vec<Vec<S>>>; 2]);

/// What one node range of [`SphereXc::pauli_nodes`] gives: the energy, the potentials and, when
/// the tapes are kept, the tapes of its nodes in order.
type NodeRange<S> = (S, [DMatrix<S>; 4], Vec<Vec<Vec<S>>>);

/// The energy of a sphere and the potential `dE/dD_c` of each Pauli channel (`p x p`, real
/// symmetric, the layout of [`super::Evaluation`]).
pub struct PauliEvaluation<S = f64> {
    /// `E[n1 + n_c, m1] - E[n1~ + n~_c, m1~]`.
    pub energy: S,
    /// One matrix per channel `[n, m_x, m_y, m_z]`.
    pub potentials: [DMatrix<S>; 4],
}

impl<S: GridReal + Scalar> SphereXc<S> {
    /// `E[D]` and `dE/dD_c` at the real symmetric channel matrices `d = [D_n, D_x, D_y, D_z]`
    /// (`p x p`, in the projector layout; the real symmetric part of a Hermitian channel matrix
    /// is the only part a density sees).
    pub fn evaluate_pauli(&self, ctx: &Context, d: &[DMatrix<S>; 4]) -> Result<PauliEvaluation<S>> {
        let p = self.projectors();
        if d.iter().any(|m| m.shape() != (p, p)) {
            return Err(invalid("a sphere density matrix is p x p, one per channel"));
        }
        let reduction = Reduction::new(&self.name, self.relativistic)?;
        let mut energy = S::ZERO;
        let mut potentials: [DMatrix<S>; 4] = std::array::from_fn(|_| DMatrix::<S>::zeros(p, p));
        for (side, sign) in self.sides.iter().zip([S::ONE, -S::ONE]) {
            let (e, v, _) = self.pauli_side(ctx, &reduction, side, d, None, Tapes::Drop)?;
            energy += sign * e;
            for (total, part) in potentials.iter_mut().zip(&v) {
                *total += part.map(|x| sign * x);
            }
        }
        Ok(PauliEvaluation { energy, potentials })
    }

    /// The [`PauliSeries`] at the channel matrices `d` along the change `delta` (both
    /// `[n, m_x, m_y, m_z]`, `p x p`, real symmetric): the noncollinear reduction's own directional
    /// derivative and second change at each point ([`GridReal::noncollinear_slope`],
    /// [`GridReal::noncollinear_second`]), the same ones the grid's kernel takes; without `second`
    /// only the first order is formed.
    pub fn pauli_series(
        &self,
        ctx: &Context,
        d: &[DMatrix<S>; 4],
        delta: &[DMatrix<S>; 4],
        second: bool,
    ) -> Result<PauliSeries<S>> {
        let p = self.projectors();
        if d.iter().chain(delta).any(|m| m.shape() != (p, p)) {
            return Err(invalid("a sphere density matrix is p x p, one per channel"));
        }
        let reduction = Reduction::new(&self.name, self.relativistic)?;
        let mut series = [
            std::array::from_fn(|_| DMatrix::<S>::zeros(p, p)),
            std::array::from_fn(|_| DMatrix::<S>::zeros(p, p)),
        ];
        for (side, sign) in self.sides.iter().zip([S::ONE, -S::ONE]) {
            let orders = if second { 2 } else { 1 };
            for (order, total) in [Order::First, Order::Second]
                .into_iter()
                .zip(&mut series)
                .take(orders)
            {
                let (_, v, _) =
                    self.pauli_side(ctx, &reduction, side, d, Some((delta, order)), Tapes::Drop)?;
                for (t, part) in total.iter_mut().zip(&v) {
                    *t += part.map(|x| sign * x);
                }
            }
        }
        let [first, second] = series;
        Ok(PauliSeries { first, second })
    }

    /// The first change of the four operators at `d` along `delta` (the `first` of
    /// [`Self::pauli_series`]), with the Hessian tapes of `d` kept in `tapes` at the first call and
    /// replayed at the next ones: the same `d` must be passed every time.
    pub fn pauli_first_with(
        &self,
        ctx: &Context,
        d: &[DMatrix<S>; 4],
        delta: &[DMatrix<S>; 4],
        tapes: &mut Option<PauliTapes<S>>,
    ) -> Result<[DMatrix<S>; 4]> {
        let p = self.projectors();
        if d.iter().chain(delta).any(|m| m.shape() != (p, p)) {
            return Err(invalid("a sphere density matrix is p x p, one per channel"));
        }
        let reduction = Reduction::new(&self.name, self.relativistic)?;
        let mut first: [DMatrix<S>; 4] = std::array::from_fn(|_| DMatrix::<S>::zeros(p, p));
        let mut kept: [Vec<Vec<Vec<S>>>; 2] = [vec![], vec![]];
        for (index, (side, sign)) in self.sides.iter().zip([S::ONE, -S::ONE]).enumerate() {
            let change = Some((delta, Order::First));
            let (_, v, mine) = match tapes.as_ref() {
                Some(held) => self.pauli_side(
                    ctx,
                    &reduction,
                    side,
                    d,
                    change,
                    Tapes::Replay(&held.0[index]),
                )?,
                None => self.pauli_side(ctx, &reduction, side, d, change, Tapes::Keep)?,
            };
            kept[index] = mine;
            for (t, part) in first.iter_mut().zip(&v) {
                *t += part.map(|x| sign * x);
            }
        }
        if tapes.is_none() {
            *tapes = Some(PauliTapes(kept));
        }
        Ok(first)
    }

    fn pauli_side(
        &self,
        ctx: &Context,
        reduction: &Reduction,
        side: &Side<S>,
        d: &[DMatrix<S>; 4],
        change: Option<(&[DMatrix<S>; 4], Order)>,
        tapes: Tapes<'_, S>,
    ) -> Result<(S, [DMatrix<S>; 4], Vec<Vec<Vec<S>>>)> {
        let p = self.projectors();
        let nodes = self.r.len();
        let width = nodes.div_ceil(NODE_PIECES).max(1);
        let pieces = ctx.run(|| {
            mandacaru_kernels::runtime::region(|scope| {
                for start in (0..nodes).step_by(width) {
                    let range = start..(start + width).min(nodes);
                    scope.spawn(move || self.pauli_nodes(reduction, side, d, change, tapes, range));
                }
            })
        });
        let mut energy = Accumulator::new(S::ZERO);
        let mut potentials: [DMatrix<S>; 4] = std::array::from_fn(|_| DMatrix::<S>::zeros(p, p));
        let mut kept = vec![];
        for piece in pieces {
            let (e, v, mine) = piece?;
            energy.add(e);
            for (total, part) in potentials.iter_mut().zip(&v) {
                *total += part;
            }
            kept.extend(mine);
        }
        Ok((energy.total(), potentials, kept))
    }

    fn pauli_nodes(
        &self,
        reduction: &Reduction,
        side: &Side<S>,
        d: &[DMatrix<S>; 4],
        change: Option<(&[DMatrix<S>; 4], Order)>,
        tapes: Tapes<'_, S>,
        range: std::ops::Range<usize>,
    ) -> Result<NodeRange<S>> {
        let p = self.projectors();
        let n = self.directions.len();
        let (zero, two) = (S::ZERO, <S as Real>::constant(2.));
        let mut energy = Accumulator::new(zero);
        let mut potentials: [DMatrix<S>; 4] = std::array::from_fn(|_| DMatrix::<S>::zeros(p, p));
        let mut phi = DMatrix::<S>::zeros(n, p);
        let mut grad = [
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
            DMatrix::<S>::zeros(n, p),
        ];
        let mut kept: Vec<Vec<Vec<S>>> = vec![];
        for k in range {
            let radius = self.r[k];
            if self.shell[k] == zero {
                if matches!(tapes, Tapes::Keep) {
                    kept.push(vec![]);
                }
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
            // The value and gradient of each channel at the directions of this node; the frozen
            // core is a charge.
            let mut value = [vec![zero; n], vec![zero; n], vec![zero; n], vec![zero; n]];
            let mut slope = [
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
            ];
            for ch in 0..4 {
                let m = &phi * &d[ch];
                for j in 0..n {
                    let mut v = zero;
                    let mut g = [zero; 3];
                    for a in 0..p {
                        let weight = m[(j, a)];
                        v += weight * phi[(j, a)];
                        for c in 0..3 {
                            g[c] += two * weight * grad[c][(j, a)];
                        }
                    }
                    value[ch][j] = v;
                    slope[ch][j] = g;
                }
            }
            // The change's own values and gradients (no core), when a derivative is asked.
            let mut dvalue = [vec![zero; n], vec![zero; n], vec![zero; n], vec![zero; n]];
            let mut dslope = [
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
                vec![[zero; 3]; n],
            ];
            if let Some((delta, _)) = change {
                for ch in 0..4 {
                    let m = &phi * &delta[ch];
                    for j in 0..n {
                        let mut v = zero;
                        let mut g = [zero; 3];
                        for a in 0..p {
                            let weight = m[(j, a)];
                            v += weight * phi[(j, a)];
                            for c in 0..3 {
                                g[c] += two * weight * grad[c][(j, a)];
                            }
                        }
                        dvalue[ch][j] = v;
                        dslope[ch][j] = g;
                    }
                }
            }
            let mut node_tapes: Vec<Vec<S>> = vec![];
            let mut weight_p = [vec![zero; n], vec![zero; n], vec![zero; n], vec![zero; n]];
            let mut field: [DMatrix<S>; 4] = std::array::from_fn(|_| DMatrix::<S>::zeros(n, p));
            for j in 0..n {
                let w = self.weights[j] * self.shell[k];
                let u = self.directions[j];
                let mut grad_n = slope[0][j];
                for c in 0..3 {
                    grad_n[c] += side.core_slope[k] * u[c];
                }
                let fields = Fields {
                    n: value[0][j] + side.core[k],
                    m: [value[1][j], value[2][j], value[3][j]],
                    grad_n,
                    // `grad_m[i][a] = d_i m_a`.
                    grad_m: std::array::from_fn(|i| {
                        [slope[1][j][i], slope[2][j][i], slope[3][j][i]]
                    }),
                };
                let out = match change {
                    None => S::noncollinear_point(reduction, &fields)?,
                    Some((_, order)) => {
                        let change = Fields {
                            n: dvalue[0][j],
                            m: [dvalue[1][j], dvalue[2][j], dvalue[3][j]],
                            grad_n: dslope[0][j],
                            grad_m: std::array::from_fn(|i| {
                                [dslope[1][j][i], dslope[2][j][i], dslope[3][j][i]]
                            }),
                        };
                        match order {
                            Order::First => match tapes {
                                Tapes::Replay(held) => {
                                    S::noncollinear_slope(reduction, &held[k][j], &fields, &change)?
                                }
                                Tapes::Drop | Tapes::Keep => {
                                    let tape = S::noncollinear_record(reduction, &fields)?;
                                    let out =
                                        S::noncollinear_slope(reduction, &tape, &fields, &change)?;
                                    if matches!(tapes, Tapes::Keep) {
                                        node_tapes.push(tape);
                                    }
                                    out
                                }
                            },
                            Order::Second => S::noncollinear_second(reduction, &fields, &change)?,
                        }
                    }
                };
                energy.add(w * out.energy);
                weight_p[0][j] = w * out.n;
                for a in 0..3 {
                    weight_p[a + 1][j] = w * out.m[a];
                }
                if self.kind.gradient() {
                    for ch in 0..4 {
                        let flux: [S; 3] = if ch == 0 {
                            out.flux_n
                        } else {
                            std::array::from_fn(|i| out.flux_m[i][ch - 1])
                        };
                        for a in 0..p {
                            let mut v = zero;
                            for c in 0..3 {
                                v += flux[c] * grad[c][(j, a)];
                            }
                            field[ch][(j, a)] = w * v;
                        }
                    }
                }
            }
            for ch in 0..4 {
                let mut scaled = phi.clone();
                for j in 0..n {
                    for a in 0..p {
                        scaled[(j, a)] *= weight_p[ch][j];
                    }
                }
                let mut v = phi.transpose() * scaled;
                if self.kind.gradient() {
                    let cross = phi.transpose() * &field[ch];
                    v += &cross + cross.transpose();
                }
                potentials[ch] += v;
            }
            if matches!(tapes, Tapes::Keep) {
                kept.push(node_tapes);
            }
        }
        Ok((energy.total(), potentials, kept))
    }
}
