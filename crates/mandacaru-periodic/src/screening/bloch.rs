//! The Kohn-Sham states of one k-point as the static response reads them: energies, the weight of
//! each state in the correlated (target) subspace, the pseudo Bloch functions on the cell grid and
//! their projector overlaps. A view: the samples belong to a Wannier frame (or to a test). The
//! energies, the weights and the projector overlaps are in the scalar `R` of the calculation.
use crate::invalid;
use mandacaru_math::{storage::ComplexRead, storage::ComplexSamples, Context, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

pub struct Bloch<'a, R: Real = f64> {
    /// The k-point in the reciprocal lattice's coordinates.
    pub fractional: [f64; 3],
    /// The first `energies.len()` states, ascending, in Hartree on the SCF's Fermi scale.
    pub energies: &'a [R],
    /// Each state's weight `p_a = sum_{n in T} |<psi_a|S|phi_n>|^2` in the target subspace.
    pub target: Vec<R>,
    /// State `a` is `samples[a * n .. (a + 1) * n]`: the Bloch function (not its periodic part)
    /// at the grid points of the cell. A spinor's (`components == 2`) samples are
    /// `[component][state][point]` over exactly the `energies.len()` states.
    pub samples: &'a ComplexSamples,
    /// Rows `<psi_a|p_i>` over the crystal's projectors (a spinor's: `(component, state)`);
    /// `None` for states without a PAW augmentation.
    pub projections: Option<&'a DMatrix<Complex<R>>>,
    /// Grid points of the cell.
    pub points: usize,
    /// 1, or 2 for spinors (the transition densities are charge densities, summed over both).
    pub components: usize,
}

impl<'a, R: Real> Bloch<'a, R> {
    pub fn check(&self) -> Result<()> {
        let bands = self.energies.len();
        let rows = self.components * bands;
        let slack = R::constant(1e-10);
        if bands == 0
            || !(1..=2).contains(&self.components)
            || self.target.len() != bands
            || self.samples.len() < rows * self.points
            || (self.components == 2 && self.samples.len() != rows * self.points)
            || self.projections.is_some_and(|p| p.nrows() < rows)
            || self.energies.iter().any(|e| !e.is_finite_value())
            || self
                .target
                .iter()
                .any(|p| !(*p >= -slack && *p <= R::ONE + slack))
        {
            return Err(invalid(
                "the Kohn-Sham states of a k-point are inconsistent",
            ));
        }
        Ok(())
    }
    pub fn bands(&self) -> usize {
        self.energies.len()
    }
    /// The grid values of state `a` (its first component).
    pub fn state(&self, ctx: &Context, a: usize) -> Result<ComplexRead<'_>> {
        self.samples.read_range(ctx, a * self.points, self.points)
    }
    /// `<psi_a|p_i>` of state `a` (its first component); empty without a PAW augmentation.
    pub fn projection(&self, a: usize) -> Vec<Complex<R>> {
        self.component_projection(a, 0)
    }
    /// `<psi_a^c|p_i>` of component `c` of state `a`; empty without a PAW augmentation.
    pub fn component_projection(&self, a: usize, c: usize) -> Vec<Complex<R>> {
        let row = c * self.bands() + a;
        self.projections
            .map(|p| (0..p.ncols()).map(|i| p[(row, i)]).collect())
            .unwrap_or_default()
    }
}
