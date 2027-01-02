//! The sums between the points and the reciprocal vectors. In float64 they are non-uniform fast
//! Fourier transforms ([`mandacaru_math::nufft`]), whose cost is linear in the points and the
//! vectors up to the logarithm of the mesh. The float32 route keeps the direct sums.
use super::{batch::orders, *};
use mandacaru_math::{gemm::real_product, nufft::NufftPlan};
use nalgebra::DMatrix;

/// The vectors of one matrix product of the model sums.
const VECTORS: usize = 1024;

impl<R: GridReal + Erfc> Electrostatics<R> {
    /// `sum_G a_G cos(G.r) - b_G sin(G.r)` using a precomputed [`NufftPlan`] (float64) or direct
    /// plane-wave sum at `points` (float32).
    pub(in super::super) fn at_points_planned(
        &self,
        coefficients: &[(R, R)],
        points: &[usize],
        plan: &NufftPlan,
    ) -> Vec<R> {
        if std::mem::size_of::<R>() == 4 {
            return self.at_points(coefficients, points);
        }
        let c: Vec<(f64, f64)> = coefficients
            .iter()
            .map(|c| (c.0.report(), c.1.report()))
            .collect();
        self.nufft
            .evaluate_planned(&c, plan)
            .into_iter()
            .map(R::constant)
            .collect()
    }

    /// `(sum_i w_i cos(G.r_i), -sum_i w_i sin(G.r_i))` using a precomputed [`NufftPlan`] (float64).
    pub(in super::super) fn to_vectors_planned(
        &self,
        plan: &NufftPlan,
        weight: impl Fn(usize) -> R + Sync,
    ) -> Vec<(R, R)> {
        self.nufft
            .project_planned(plan, |i| weight(i).report())
            .into_iter()
            .map(|c| (R::constant(c.0), R::constant(c.1)))
            .collect()
    }

    /// The gradient of `sum_G a_G cos(G.r) - b_G sin(G.r)` using a precomputed [`NufftPlan`].
    pub(in super::super) fn gradient_at_points_planned(
        &self,
        coefficients: &[(R, R)],
        points: &[usize],
        plan: &NufftPlan,
    ) -> Vec<[R; 3]> {
        let mut out = vec![[R::ZERO; 3]; points.len()];
        for j in 0..3 {
            let c: Vec<(R, R)> = coefficients
                .iter()
                .zip(&self.gvectors)
                .map(|(c, (_, g))| {
                    let g = R::constant(g[j]);
                    (-c.1 * g, c.0 * g)
                })
                .collect();
            for (o, v) in out.iter_mut().zip(self.at_points_planned(&c, points, plan)) {
                o[j] = v;
            }
        }
        out
    }

    /// `sum_G a_G cos(G.r) - b_G sin(G.r)` at every point of `points`.
    pub(super) fn at_points(&self, coefficients: &[(R, R)], points: &[usize]) -> Vec<R> {
        if std::mem::size_of::<R>() == 4 {
            return points
                .par_chunks(LANES)
                .map_init(
                    || self.vectors.phases::<LANES>(),
                    |phases, batch| {
                        set_phases(phases, &self.fractional, self.reach, batch);
                        let sums = planewave::sum(&self.vectors, phases, coefficients);
                        sums[..batch.len()].to_vec()
                    },
                )
                .flatten_iter()
                .collect();
        }
        let c: Vec<(f64, f64)> = coefficients
            .iter()
            .map(|c| (c.0.report(), c.1.report()))
            .collect();
        self.nufft
            .evaluate(&c, points.len(), |i| self.fractional[points[i]])
            .into_iter()
            .map(R::constant)
            .collect()
    }

    /// `(sum_i w_i cos(G.r_i), -sum_i w_i sin(G.r_i))` of every vector over the points
    /// `point(0..count)` (float64).
    pub(super) fn to_vectors(
        &self,
        count: usize,
        point: impl Fn(usize) -> usize + Sync,
        weight: impl Fn(usize) -> R + Sync,
    ) -> Vec<(R, R)> {
        self.nufft
            .project(count, |i| self.fractional[point(i)], |i| weight(i).report())
            .into_iter()
            .map(|c| (R::constant(c.0), R::constant(c.1)))
            .collect()
    }

    /// The gradient of `sum_G a_G cos(G.r) - b_G sin(G.r)` at every point of `points` (float64).
    #[allow(dead_code)]
    pub(super) fn gradient_at_points(
        &self,
        coefficients: &[(R, R)],
        points: &[usize],
    ) -> Vec<[R; 3]> {
        let mut out = vec![[R::ZERO; 3]; points.len()];
        for j in 0..3 {
            let c: Vec<(R, R)> = coefficients
                .iter()
                .zip(&self.gvectors)
                .map(|(c, (_, g))| {
                    let g = R::constant(g[j]);
                    (-c.1 * g, c.0 * g)
                })
                .collect();
            for (o, v) in out.iter_mut().zip(self.at_points(&c, points)) {
                o[j] = v;
            }
        }
        out
    }

    /// `(cos, sin)` of `-G . R_a` of the vectors `first..first + width`, atoms by vectors.
    fn atom_phases(&self, atoms: usize, first: usize, width: usize) -> (DMatrix<R>, DMatrix<R>) {
        let at = |a: usize, i: usize| self.phase[(first + i) * atoms + a];
        (
            DMatrix::from_fn(atoms, width, |a, i| at(a, i).0),
            DMatrix::from_fn(atoms, width, |a, i| at(a, i).1),
        )
    }

    /// The reciprocal coefficients of the model density of the moments `[atom][lm]`:
    /// `sum_a sum_lm model(G, lm) (-i)^l q_a,lm e^(-i G . R_a)`, as a matrix product over the
    /// atoms in float64.
    pub(in super::super) fn model_density(&self, moments: &[Vec<R>]) -> Vec<(R, R)> {
        let nmodel = count(self.lmodel);
        let (atoms, ng) = (moments.len(), self.gvectors.len());
        let of = orders(nmodel);
        if std::mem::size_of::<R>() == 4 {
            return (0..ng)
                .map(|ig| {
                    let mut sum = (R::ZERO, R::ZERO);
                    for a in 0..atoms {
                        let (pc, ps) = self.phase[ig * atoms + a];
                        let (mut re, mut im) = (R::ZERO, R::ZERO);
                        for lm in 0..nmodel {
                            let coefficient = self.model[ig * nmodel + lm] * moments[a][lm];
                            match of[lm] % 4 {
                                0 => re += coefficient,
                                1 => im -= coefficient,
                                2 => re -= coefficient,
                                _ => im += coefficient,
                            }
                        }
                        sum.0 += re * pc - im * ps;
                        sum.1 += re * ps + im * pc;
                    }
                    sum
                })
                .collect();
        }
        let q = DMatrix::from_fn(nmodel, atoms, |lm, a| moments[a][lm]);
        let mut out = vec![(R::ZERO, R::ZERO); ng];
        out.par_chunks_mut(VECTORS)
            .enumerate()
            .for_each(|(block, out)| {
                let first = block * VECTORS;
                let (c, s) = self.atom_phases(atoms, first, out.len());
                let (c, s) = (real_product(&q, &c), real_product(&q, &s));
                for (i, out) in out.iter_mut().enumerate() {
                    let model = &self.model[(first + i) * nmodel..(first + i + 1) * nmodel];
                    let (mut re, mut im) = (R::ZERO, R::ZERO);
                    for lm in 0..nmodel {
                        let (x, y) = (model[lm] * c[(lm, i)], model[lm] * s[(lm, i)]);
                        match of[lm] % 4 {
                            0 => (re += x, im += y),
                            1 => (re += y, im -= x),
                            2 => (re -= x, im -= y),
                            _ => (re -= y, im += x),
                        };
                    }
                    *out = (re, im);
                }
            });
        out
    }

    /// The transpose of [`Self::model_density`]: the moments' adjoint `[atom][lm]` from the
    /// reciprocal coefficients of the adjoint.
    pub(in super::super) fn model_adjoint(&self, recip: &[(R, R)]) -> Vec<Vec<R>> {
        let nmodel = count(self.lmodel);
        let ng = self.gvectors.len();
        let atoms = self.phase.len() / ng.max(1);
        let of = orders(nmodel);
        let mut out = vec![vec![R::ZERO; nmodel]; atoms];
        if std::mem::size_of::<R>() == 4 {
            for ig in 0..ng {
                for a in 0..atoms {
                    let (pc, ps) = self.phase[ig * atoms + a];
                    for lm in 0..nmodel {
                        let (re, im): (f64, f64) = match of[lm] % 4 {
                            0 => (1., 0.),
                            1 => (0., -1.),
                            2 => (-1., 0.),
                            _ => (0., 1.),
                        };
                        let (re, im) = (R::constant(re), R::constant(im));
                        let d0 = re * pc - im * ps;
                        let d1 = re * ps + im * pc;
                        out[a][lm] +=
                            self.model[ig * nmodel + lm] * (recip[ig].0 * d0 + recip[ig].1 * d1);
                    }
                }
            }
            return out;
        }
        let parts: Vec<DMatrix<R>> = (0..ng.div_ceil(VECTORS))
            .into_par_iter()
            .map(|block| {
                let first = block * VECTORS;
                let width = VECTORS.min(ng - first);
                let mut on_c = DMatrix::<R>::zeros(nmodel, width);
                let mut on_s = DMatrix::<R>::zeros(nmodel, width);
                for i in 0..width {
                    let (x, y) = recip[first + i];
                    for lm in 0..nmodel {
                        let m = self.model[(first + i) * nmodel + lm];
                        let (c, s) = match of[lm] % 4 {
                            0 => (x, y),
                            1 => (-y, x),
                            2 => (-x, -y),
                            _ => (y, -x),
                        };
                        on_c[(lm, i)] = m * c;
                        on_s[(lm, i)] = m * s;
                    }
                }
                let (c, s) = self.atom_phases(atoms, first, width);
                let mut part = real_product(&on_c, &c.transpose());
                part += real_product(&on_s, &s.transpose());
                part
            })
            .collect();
        for part in parts {
            for (a, row) in out.iter_mut().enumerate() {
                for (lm, v) in row.iter_mut().enumerate() {
                    *v += part[(lm, a)];
                }
            }
        }
        out
    }
}
