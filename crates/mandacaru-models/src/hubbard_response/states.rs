//! The bare response as a sum over states, from the eigenpairs of the ground state.
use crate::invalid;
use mandacaru_math::{Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Two levels closer than this (the energy unit of the caller) are one degenerate level:
/// the quotient `(f_n - f_m) / (e_n - e_m)` is replaced by the slope `df/de`.
pub const DEGENERATE: f64 = 1e-10;
/// A sum of slopes below this is a gapped system at tiny width: the Fermi-level term has
/// nothing to move and is skipped instead of divided.
pub const NO_SLOPE: f64 = 1e-300;

/// The states of one k-point (or the one set of a molecule).
#[derive(Clone, Copy)]
pub struct StateBlock<'a, R: Real = f64> {
    /// k-point weight.
    pub weight: R,
    pub levels: &'a [R],
    pub occupations: &'a [R],
    /// `df/de` at the levels.
    pub slopes: &'a [R],
    /// Per shell, `<n|P_I|m>` row-major over the bands.
    pub elements: &'a [&'a [Complex<R>]],
}

/// `chi0 = pairs + fermi`. The second term is the shift of the Fermi level that keeps the
/// electron number fixed; without it the result is the response at fixed potential.
pub struct StateSum<R: Real = f64> {
    pub pairs: DMatrix<R>,
    pub fermi: DMatrix<R>,
}

impl<R: Real> StateSum<R> {
    pub fn total(&self) -> DMatrix<R> {
        &self.pairs + &self.fermi
    }
}

/// ```text
/// chi0_IJ = g sum_k w_k sum_nm c_nm Re[M_I(n,m) M_J(m,n)]  -  s_I s_J / S
/// c_nm = (f_n - f_m) / (e_n - e_m),  c_nn = f'_n
/// s_I = g sum_k w_k sum_n f'_n Re M_I(n,n),  S = g sum_k w_k sum_n f'_n
/// ```
/// `degeneracy` is the spin degeneracy `g` of the occupations (2 when restricted).
pub fn sum_over_states<R: Real>(blocks: &[StateBlock<R>], degeneracy: f64) -> Result<StateSum<R>> {
    if !degeneracy.is_finite() || degeneracy <= 0. {
        return Err(invalid("the spin degeneracy must be positive"));
    }
    let shells = blocks.first().map(|b| b.elements.len()).unwrap_or(0);
    if shells == 0 {
        return Err(invalid(
            "a sum over states needs at least one block and one shell",
        ));
    }
    // The degeneracy and the thresholds are the caller's and the model's numbers, rounded once.
    let degeneracy = R::constant(degeneracy);
    let mut pairs = DMatrix::<R>::zeros(shells, shells);
    let mut s = vec![R::ZERO; shells];
    let mut total_slope = R::ZERO;
    for b in blocks {
        let bands = b.levels.len();
        let finite = b
            .levels
            .iter()
            .chain(b.occupations)
            .chain(b.slopes)
            .all(|v| v.is_finite_value());
        if !b.weight.is_finite_value() || b.weight < R::ZERO || !finite {
            return Err(invalid(
                "block weights must be finite and not negative, levels finite",
            ));
        }
        if bands == 0
            || b.occupations.len() != bands
            || b.slopes.len() != bands
            || b.elements.len() != shells
            || b.elements.iter().any(|m| m.len() != bands * bands)
        {
            return Err(invalid(format!(
                "inconsistent block: {bands} levels, {} occupations, {} slopes, {} shells of {} matrix elements",
                b.occupations.len(),
                b.slopes.len(),
                b.elements.len(),
                b.elements.first().map_or(0, |m| m.len())
            )));
        }
        let scale = b.weight * degeneracy;
        for n in 0..bands {
            total_slope += scale * b.slopes[n];
            for i in 0..shells {
                s[i] += scale * b.slopes[n] * b.elements[i][n * bands + n].re;
            }
            for m in 0..bands {
                let gap = b.levels[n] - b.levels[m];
                let c = if gap.mag() < R::constant(DEGENERATE) {
                    R::constant(0.5) * (b.slopes[n] + b.slopes[m])
                } else {
                    (b.occupations[n] - b.occupations[m]) / gap
                };
                for i in 0..shells {
                    let a = b.elements[i][n * bands + m];
                    for j in 0..shells {
                        pairs[(i, j)] += scale * c * (a * b.elements[j][m * bands + n]).re;
                    }
                }
            }
        }
    }
    // The floor is `NO_SLOPE`, or the smallest normal number where `R` cannot hold it.
    let floor = if R::constant(NO_SLOPE) > R::TINY {
        R::constant(NO_SLOPE)
    } else {
        R::TINY
    };
    let fermi = if total_slope.mag() < floor {
        DMatrix::zeros(shells, shells)
    } else {
        DMatrix::from_fn(shells, shells, |i, j| -s[i] * s[j] / total_slope)
    };
    Ok(StateSum { pairs, fermi })
}
