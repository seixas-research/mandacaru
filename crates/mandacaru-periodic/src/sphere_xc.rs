//! The exact exchange-correlation of a PAW sphere taken as a remainder against its own reference
//! atom, in the scalar of the run: the one core the crystal's spheres
//! ([`crate::sphere_hartree`]) and the molecule's (`mandacaru-molecular`) both wrap.
//!
//! A dataset stores the sphere's xc linearized at the reference occupation `D0`, which the
//! Hamiltonian carries to first order. What the linearization leaves out is the remainder
//! `E_xc(D) - E_xc(D0) - Tr[v0 (D - D0)]`, with `E_xc(D0)` and `v0 = dE/dD(D0)` of the evaluator's
//! own radial rule ([`SphereXc`]): second order in `D - D0`, so the rule's own error enters at
//! second order only. [`XcRemainder`] holds the evaluator, `D0`, `v0` and `E_xc(D0)` in the
//! evaluator's real-harmonic dual layout; a route supplies the density matrices in that layout (the
//! crystal through its complex-harmonic unitary, the molecule through the inverse Vanderbilt
//! matrix of a raw projector basis) and carries the operators back.
use crate::real::PeriodicReal;
use mandacaru_math::{Context, Result};
use mandacaru_paw::{
    atom_terms::view,
    data::Species,
    onecenter_xc::{
        AngularRule, Hessian, OperatorSeries, PauliSeries, PauliTapes, SphereXc, SPHERE_DEGREE,
    },
    pair_tables::layout,
};
use nalgebra::DMatrix;

/// The exact xc sphere of one species with its reference, in the scalar `R` (the dataset's tables
/// are read in float64 and rounded once when it is built).
pub struct XcRemainder<R> {
    sphere: SphereXc<R>,
    /// The reference occupation and the evaluator's potential at it, in its layout.
    d0: DMatrix<R>,
    v0: DMatrix<R>,
    /// `E_xc(D0)`.
    e0: R,
}

impl<R: PeriodicReal> XcRemainder<R> {
    /// The sphere of `species` (read on its dual partial waves) for `functional`, its reference
    /// energy and potential taken with the evaluator's rule: the angular `rule` of the crystal's
    /// lattice ([`mandacaru_paw::onecenter_xc::lattice_sphere_rule`]), the Cartesian Lebedev rule
    /// for `None` (a molecule).
    pub fn new(
        ctx: &Context,
        species: &Species,
        functional: &str,
        rule: Option<&AngularRule>,
    ) -> Result<Self> {
        let sphere = R::sphere_xc(species, functional, SPHERE_DEGREE, rule)?;
        let real = layout(&view(species));
        let n = real.len();
        let mut d0 = DMatrix::<f64>::zeros(n, n);
        for (x, a) in real.iter().enumerate() {
            for (y, b) in real.iter().enumerate() {
                if a.channel == b.channel && a.m == b.m {
                    d0[(x, y)] = species.channels[a.channel].reference[(a.radial, b.radial)];
                }
            }
        }
        // The reference's energy and potential of the evaluator's own radial rule: the remainder
        // is taken against them, so it is second order in `D - D0` in that rule (the dataset's
        // linear terms stay what the Hamiltonian applies at first order).
        let d0 = d0.map(R::constant);
        let reference = R::sphere_xc_evaluate(&sphere, ctx, std::slice::from_ref(&d0))?;
        let v0 = reference.potentials[0].clone();
        Ok(Self {
            sphere,
            d0,
            v0,
            e0: reference.energy,
        })
    }

    /// `(E_xc(D) - E_xc(D0) - Tr[v0 (sum_s D_s - D0)], V_s - v0)` at the real symmetric density
    /// matrices `d` (one per spin channel, or the charge alone), in the evaluator's layout.
    pub fn evaluate(&self, ctx: &Context, d: &[DMatrix<R>]) -> Result<(R, Vec<DMatrix<R>>)> {
        let total = d
            .iter()
            .fold(DMatrix::zeros(d[0].nrows(), d[0].ncols()), |a, b| a + b);
        let evaluation = R::sphere_xc_evaluate(&self.sphere, ctx, d)?;
        let mut linear = R::ZERO;
        for (v, (x, x0)) in self.v0.iter().zip(total.iter().zip(self.d0.iter())) {
            linear += *v * (*x - *x0);
        }
        let energy = evaluation.energy - self.e0 - linear;
        let operators = evaluation.potentials.iter().map(|v| v - &self.v0).collect();
        Ok((energy, operators))
    }

    /// The second derivative of the sphere's energy at `d`
    /// ([`SphereXc::hessian`]), in the scalar `R` throughout.
    pub fn hessian(&self, ctx: &Context, d: &[DMatrix<R>]) -> Result<Hessian<R>> {
        R::sphere_xc_hessian(&self.sphere, ctx, d)
    }

    /// [`Self::evaluate`] for the four Pauli channels `[n, m_x, m_y, m_z]` of a spinor state
    /// (`d[0]` is the charge matrix): the remainder is taken against the unpolarized reference,
    /// whose potential is in the charge channel alone, so the operators are
    /// `V_c - [c = 0] v0`.
    pub fn evaluate_pauli(
        &self,
        ctx: &Context,
        d: &[DMatrix<R>; 4],
    ) -> Result<(R, [DMatrix<R>; 4])> {
        let at = R::sphere_xc_pauli(&self.sphere, ctx, d)?;
        let mut linear = R::ZERO;
        for (v, (x, x0)) in self.v0.iter().zip(d[0].iter().zip(self.d0.iter())) {
            linear += *v * (*x - *x0);
        }
        let [charge, x, y, z] = at.potentials;
        Ok((at.energy - self.e0 - linear, [charge - &self.v0, x, y, z]))
    }

    /// The first and second change of the two spin operators of the sphere at `d` along `delta`
    /// ([`SphereXc::operator_series`]); the reference's `v0` is a constant, so they are the
    /// changes of the remainder's operators too.
    pub fn series(
        &self,
        ctx: &Context,
        d: &[DMatrix<R>; 2],
        delta: &[DMatrix<R>; 2],
        second: bool,
    ) -> Result<OperatorSeries<R>> {
        R::sphere_xc_series(&self.sphere, ctx, d, delta, second)
    }

    /// [`Self::series`] for the four Pauli channels ([`SphereXc::pauli_series`]).
    pub fn pauli_series(
        &self,
        ctx: &Context,
        d: &[DMatrix<R>; 4],
        delta: &[DMatrix<R>; 4],
        second: bool,
    ) -> Result<PauliSeries<R>> {
        R::sphere_xc_pauli_series(&self.sphere, ctx, d, delta, second)
    }

    /// The first change of [`Self::pauli_series`] with the Hessian tapes of `d` kept in `tapes`
    /// at the first call and replayed at the next ones (the same `d` every time).
    pub fn pauli_first(
        &self,
        ctx: &Context,
        d: &[DMatrix<R>; 4],
        delta: &[DMatrix<R>; 4],
        tapes: &mut Option<PauliTapes<R>>,
    ) -> Result<[DMatrix<R>; 4]> {
        R::sphere_xc_pauli_first(&self.sphere, ctx, d, delta, tapes)
    }
}
