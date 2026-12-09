//! H-5 and H-6: the projections `C(k)` of the compensation moments and of the one-center terms
//! move with the strain (`dC_ab`, the spheres rigid about their atoms); their response `Z` is
//! the one the force engine contracts with `dC / dR` (`dE = 2 Re sum_k tr[dC_k Z_k]`, the weights
//! `w_k`, the spin factor and `-a/2` already inside). It is contracted here per k-point, never
//! added to the semilocal response of the pulay terms (that would weight it twice).
use super::{Tangents, Terms};
use crate::stress_terms::Directions;
use crate::{
    gradient::matrix_at, gradient::ordered_sum, hybrid_gradient::Gradient, invalid, Crystal,
};
use mandacaru_math::{Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// `Re tr[left right]` of an `m x p` and a `p x m` matrix.
fn trace<R: Real>(left: &DMatrix<Complex<R>>, right: &DMatrix<Complex<R>>) -> R {
    let (m, p) = left.shape();
    ordered_sum((0..m).map(|i| {
        (0..p)
            .fold(Complex::new(R::ZERO, R::ZERO), |sum, j| {
                sum + left[(i, j)] * right[(j, i)]
            })
            .re
    }))
}

pub(super) fn contract<R: Real>(
    c: &Crystal<R>,
    tangents: &Tangents,
    gradient: &Gradient<R>,
    terms: &mut Terms,
    directions: &Directions,
) -> Result<()> {
    let nk = c.points.len();
    if gradient.compensation.len() != c.spins * nk || gradient.sphere.len() != c.spins * nk {
        return Err(invalid(
            "exchange strain: the response must hold one matrix per spin and k-point",
        ));
    }
    let mut compensation = vec![R::ZERO; directions.len()];
    let mut sphere_terms = vec![R::ZERO; directions.len()];
    for k in 0..nk {
        // The tangents of the projections are float64 geometry, rounded once.
        let dc: Vec<DMatrix<Complex<R>>> = tangents
            .projection_strain(k, directions.as_slice())?
            .iter()
            .map(matrix_at::<R>)
            .collect();
        for s in 0..c.spins {
            let at = s * nk + k;
            let (comp, sphere) = (&gradient.compensation[at], &gradient.sphere[at]);
            if comp.shape() != (c.p, c.m) || sphere.shape() != (c.p, c.m) {
                return Err(invalid("exchange strain: the response is p x m"));
            }
            for (d, dc) in dc.iter().enumerate() {
                compensation[d] += R::constant(2.) * trace(dc, comp);
                sphere_terms[d] += R::constant(2.) * trace(dc, sphere);
            }
        }
    }
    let report = |values: &[R]| values.iter().map(|v| v.report()).collect::<Vec<f64>>();
    terms.compensation = directions.assemble(&report(&compensation));
    terms.sphere = directions.assemble(&report(&sphere_terms));
    Ok(())
}
