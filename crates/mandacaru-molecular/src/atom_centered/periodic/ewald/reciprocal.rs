//! The sums between the points and the reciprocal vectors. In float64 they are non-uniform fast
//! Fourier transforms ([`mandacaru_math::nufft`]), whose cost is linear in the points and the
//! vectors up to the logarithm of the mesh. The float32 route keeps the direct sums.
use super::*;

impl<R: GridReal + Erfc> Electrostatics<R> {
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
}
