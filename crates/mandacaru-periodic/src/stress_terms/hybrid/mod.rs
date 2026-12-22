//! The strain derivative of the periodic screened exact exchange: scalar
//! collinear and spinor crystals on the whole k mesh, its time-reversal half, or a mesh reduced by
//! space-group operations (the sources are then the rotated images of the listed points,
//! [`crate::star`]; the ket tangent of an image is the listed point's, rotated with it,
//! along a strain direction the operations leave invariant, or averaged over them afterwards).
//!
//! The Mermin free energy of a hybrid is `F = E_semilocal[D; eps] + E_x[D; eps] - T S` with the
//! exchange `E_x = -(a/2) mult sum_{k,q} w_k w_q (dv/N) sum_{m,n} sum_G v(Q_G) |F_mn(G)|^2 + E_oc[P]`,
//! quadratic in the density matrix `D` (the AO coefficients and occupations, which a strain does
//! not move). The stress is the semilocal chain rule of [`super`] with `W` built from the bands of
//! THE HYBRID `H` (the engine's job), plus the explicit derivative of `E_x` at fixed `D`. Its
//! strain dependences, each a [`Terms`] entry:
//!
//! | entry | what strains |
//! |---|---|
//! | `jacobian` (H-1) | `dv` of the prefactor `dv / N`: `delta_ab E_x^pair` (grid, cross and compensation parts; NOT `E_oc`) |
//! | `kernel` (H-2) | `v(squares)`, `squares = mean_alias |k_diff + G|^2`: `v'(s) ds_ab`, `ds_ab = -2 mean_alias(Q_a Q_b)`; at `Q = 0` nothing for `exxdiv = none`, `delta_ab (v_bar - v(q_c))` for Gygi-Baldereschi |
//! | `shape_volume`, `shape_form` (H-3) | `T_a = hat_a(Q) e^{iG.r0} / dv`: `-delta_ab T_a` and `-Q_a d_b f_a` (the slope of the shape table at the plain wrapped `Q`) |
//! | `bra`, `ket` (H-4) | the grid pair `conj(u_m(k)) psi_n(q)`, both slots: `A_ab` of [`StrainSamples`] |
//! | `compensation`, `sphere` (H-5, H-6) | the projections `C(k)`, `C(q)`: `2 Re tr[dC_ab Z]` with the response `Z` of [`crate::hybrid_gradient::explicit`] (its own weights folded in) |
//!
//! There is NO strain analogue of the force's phase term: `Q.R`, `G.r0` and `k.r` do not strain.
//! The one-center energy `E_oc` is a function of the projected density alone (rigid spheres,
//! frozen potentials): it enters through `Z` and `dC`.
//!
//! Convention and units: those of [`super`]; every entry is `dE/d eps_ab` in Hartree, the part
//! of the nine entries `[a][b]` the strain [`Directions`] reproduce.
//!
//! Memory: the periodic parts of the tangents along every direction of every k-point are held at
//! once (`n nk m N` complex values charged to the `Context`; the allocation raises when it does
//! not fit).
mod chain;
mod pass;
mod sources;

pub use sources::{Production, Sources};

use super::{Directions, Tensor};
use crate::real::PeriodicReal;
use crate::{
    gradient::scf, gradient::Bands, gradient::Layout, hybrid_gradient::explicit, invalid,
    screened_exchange::ExxDivTreatment, screened_exchange::Screening,
    setup::projection_table::SetupTables, setup::provider::Inputs, setup::pulay::Matrix,
    setup::pulay::Mesh, setup::shells::Shells, setup::spheres::Projector,
    setup::strain_samples::StrainSamples, Crystal,
};
use mandacaru_math::{
    archive::Scalar, raised_tolerance, storage::MatrixSource, Buffer, Context, Real, Result, C64,
};
use nalgebra::Matrix3;
use num_complex::Complex;

/// Whether the functional of the request has screened exact exchange.
pub fn is_hybrid(layout: &Layout) -> Result<bool> {
    Ok(mandacaru_models::functional(&layout.request.functional)?
        .screened_exchange
        .is_some())
}

/// `dE_x / d eps_ab` term by term (Hartree).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Terms {
    /// The grid-plus-compensation exchange energy the pass differentiated (`E_x - E_oc`); equal to
    /// [`crate::hybrid_gradient::Gradient::energy`].
    pub energy: f64,
    pub jacobian: Tensor<f64>,
    pub kernel: Tensor<f64>,
    pub shape_volume: Tensor<f64>,
    pub shape_form: Tensor<f64>,
    pub bra: Tensor<f64>,
    pub ket: Tensor<f64>,
    pub compensation: Tensor<f64>,
    pub sphere: Tensor<f64>,
}

impl Terms {
    pub fn parts(&self) -> [(&'static str, &Tensor<f64>); 8] {
        [
            ("exchange_jacobian", &self.jacobian),
            ("exchange_kernel", &self.kernel),
            ("exchange_shape_volume", &self.shape_volume),
            ("exchange_shape_form", &self.shape_form),
            ("exchange_bra", &self.bra),
            ("exchange_ket", &self.ket),
            ("exchange_compensation", &self.compensation),
            ("exchange_sphere", &self.sphere),
        ]
    }

    /// The sum of every entry.
    pub fn total(&self) -> Tensor<f64> {
        self.total_in::<f64>()
    }

    /// [`Self::total`] summed in the scalar `R` of the crystal (every part is an exact number of
    /// it, carried as `f64`).
    pub fn total_in<R: mandacaru_math::Real>(&self) -> Tensor<R> {
        let mut total = [[R::ZERO; 3]; 3];
        for (_, part) in self.parts() {
            for a in 0..3 {
                for b in 0..3 {
                    total[a][b] += R::constant(part[a][b]);
                }
            }
        }
        total
    }
}

/// The setup's strain tangents at the crystal's k-points: the Bloch tangents `A_ab` of the basis
/// ([`StrainSamples`]) and the projection tangents `dC_ab` with rigid spheres.
pub struct Tangents<'a> {
    ctx: &'a Context,
    shells: &'a Shells,
    lattice: Matrix3<f64>,
    mesh: Mesh,
    projectors: &'a [Projector],
    kpoints: &'a [[f64; 3]],
    projections: SetupTables,
}

impl<'a> Tangents<'a> {
    pub fn new(ctx: &'a Context, inputs: &Inputs<'a>) -> Result<Self> {
        Ok(Self {
            ctx,
            shells: inputs.shells,
            lattice: inputs.sites.lattice,
            mesh: Mesh::new(ctx, inputs.grid)?,
            projectors: inputs.projectors,
            kpoints: inputs.kpoints,
            projections: SetupTables::new(),
        })
    }

    fn point(&self, k: usize) -> Result<[f64; 3]> {
        self.kpoints
            .get(k)
            .copied()
            .ok_or_else(|| invalid("exchange strain: k-point out of range"))
    }

    /// `sum_ab E_ab A_ab` (`m x N`, function-major) at k-point `k` for the direction `e`.
    pub fn samples_along(&self, k: usize, e: &[[f64; 3]; 3]) -> Result<Buffer<C64>> {
        StrainSamples::new(self.shells, &self.lattice, &self.mesh, self.point(k)?)
            .tangent_along(self.ctx, e)
    }

    /// `sum_ab E_ab dC_ab` (`m x p`) at k-point `k` for each direction.
    pub fn projection_strain(&self, k: usize, directions: &[[[f64; 3]; 3]]) -> Result<Vec<Matrix>> {
        self.projections
            .scalar(self.ctx, self.shells, &self.lattice, self.projectors)?
            .strain(self.point(k)?, directions)
    }

    /// Raises unless the setup these tangents come from is the crystal's: its k-points, basis and
    /// projector counts and mesh.
    fn check<R: Real>(&self, c: &Crystal<R>) -> Result<()> {
        let fine = self.kpoints.len() == c.points.len()
            && self.shells.functions() == c.m
            && self.projectors.len() == c.p
            && self.mesh.len() == c.grid.index.points()
            && self
                .kpoints
                .iter()
                .zip(&c.points)
                .all(|(k, p)| (0..3).all(|a| (k[a] - p.k[a]).abs() < 1e-12));
        if fine {
            Ok(())
        } else {
            Err(invalid(
                "exchange strain: the setup is not the crystal's (k-points, basis, projectors or mesh)",
            ))
        }
    }
}

/// The exchange strain of the density matrices `matrices` (the layout of
/// `Crystal::hybrid_exchange`) of a scalar collinear hybrid crystal: the pair pass of
/// [`pass`], and the projection chain with the response `Z` of
/// [`explicit`]. `sources` supplies the two strain derivatives of the setup data that are not
/// tangents ([`Production`] is the one the stress uses).
///
/// The pass energy is tied to the energy `explicit` differentiates; they must agree to 1e-9
/// (relative to `max(|E|, 1)`), else the pass is not differentiating the exchange of the SCF.
pub fn exchange_strain<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    matrices: &[M],
    exxdiv: ExxDivTreatment,
    tangents: &Tangents,
    sources: &dyn Sources<R>,
    directions: &Directions,
) -> Result<Terms>
where
    Complex<R>: Scalar,
{
    tangents.check(c)?;
    let screening = Screening::of(c)?;
    let augmentation = c.hybrid_augmentation()?;
    let gradient = explicit(c, matrices, screening, exxdiv, &augmentation, None)?;
    let mut terms = pass::run(
        c,
        matrices,
        screening,
        exxdiv,
        &augmentation,
        tangents,
        sources,
        directions,
    )?;
    // The two energies are sums of the same pair densities in different orders: they agree to
    // 1e-9 at float64 and to the rounding of a sum over the grid at float32.
    let gate = raised_tolerance::<R>(1e-9, ENERGY_AGREEMENT_UNITS).report();
    let reference = gradient.energy.report();
    if (terms.energy - reference).abs() > gate * reference.abs().max(1.) {
        return Err(invalid(format!(
            "exchange strain: the pass energy {} is not the exchange energy {} it differentiates",
            terms.energy, reference
        )));
    }
    chain::contract(c, tangents, &gradient, &mut terms, directions)?;
    Ok(terms)
}

/// How many rounding units of the pair sums the pass energy may differ from the exchange energy
/// by, at a precision whose rounding exceeds the float64 gate.
const ENERGY_AGREEMENT_UNITS: u32 = 1000;

/// [`exchange_strain`] of the density matrices of the (re-diagonalized) `bands`, with the
/// production derivatives.
pub fn exchange_terms<R: PeriodicReal>(
    c: &Crystal<R>,
    bands: &[Vec<Bands<R>>],
    exxdiv: ExxDivTreatment,
    tangents: &Tangents,
    directions: &Directions,
) -> Result<Terms>
where
    Complex<R>: Scalar,
{
    let densities = scf::densities(c, bands)?;
    exchange_strain(c, &densities, exxdiv, tangents, &Production, directions)
}
