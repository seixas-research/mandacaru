//! The spinor half of the geometry provider: the spin-orbit union projectors and couplings of the
//! dataset, the operator `B` of [`SpinOrbit`] built from them, and the tie of the force's
//! `h^SO(k)` to the one the SCF crystal diagonalized with, and the doubled frame (`I2 x (.)`, the
//! Pauli sum of the local term) the engine contracts a spinor in.
//!
//! The projections of the Bloch sums on the spin-orbit union list stay in the scalar frame
//! (`M x P_so`); [`SpinOrbit::add_k`] contracts them with the `2M x 2M` density. The coupling is
//! applied by [`pair`](mandacaru_models::spin_orbit::pair) alone, the single source of the angular
//! algebra.
use super::{Block, Fields, SetupDerivatives};
use crate::{
    gradient::matrix_at, gradient::spin_orbit::operator, gradient::spin_orbit::SpinOrbit,
    gradient::spinor::doubled, gradient::spinor::pauli_sum, invalid, real::PeriodicReal,
    setup::pulay::tau_cross, setup::pulay::Matrix, setup::spheres::Projector,
    setup::spin_orbit::labels,
};
use mandacaru_math::{archive::Scalar, Error, Real, Result};
use num_complex::Complex;
use std::collections::BTreeMap;

/// Largest relative gap, over the entries of `h^SO`, between the force's block and the crystal's:
/// the two agree to 3.5e-13 (`setup_spin_orbit.rs`, the Python-built matrix against the Rust
/// setup), so this is about 30x that.
const BLOCK_TOLERANCE: f64 = 1e-11;

/// The gate on `h^SO` in `R`: [`BLOCK_TOLERANCE`] at float64, 16 epsilons of `R` where that is
/// larger (the crystal's block and the force's are the same float64 table rounded into `R` by
/// two routes). Measured on LiH (`periodic_float32_forces_and_stress`): a block that is zero by
/// symmetry differs by 5.1e-12 Ha at float32 (peak 6.4e-19), 200 times under the floor
/// `16 eps |B| |c|^2` = 1.0e-9 Ha (|B| 8.4e-2, |c| 8.0e-2); at float64 the gap is 4.4e-19 Ha.
pub(crate) fn block_tolerance<R: Real>() -> f64 {
    BLOCK_TOLERANCE.max(16.0 * R::EPS.report())
}
/// Below this a spin-orbit matrix element (Hartree) is numerical zero, not a signal to tie (the
/// Li2 basis has no `p` function: its block is 2e-19 and ours is exactly zero).
const BLOCK_ZERO: f64 = 1e-15;

/// The spin-orbit union projectors of every atom and the operator over them.
pub(super) struct SpinOrbitData<'a, R: Real> {
    pub projectors: &'a [Projector],
    pub operator: SpinOrbit<R>,
}

impl<'a, R: PeriodicReal> SetupDerivatives<'a, R>
where
    Complex<R>: Scalar,
{
    /// The frame the engine contracts in, from a float64 geometry matrix: `I2 x a` for a spinor,
    /// `a` itself otherwise, rounded once into `R`.
    pub(super) fn frame(&self, a: Matrix) -> Block<R> {
        self.frame_in(R::from_geometry(a))
    }

    /// The frame of a matrix already in `R`.
    pub(super) fn frame_in(&self, a: Block<R>) -> Block<R> {
        if self.layout.request.spinor {
            doubled(&a)
        } else {
            a
        }
    }

    /// The local term of a spinor: `sum_a sigma_a x G^a` over the Pauli channels of the fields.
    pub(super) fn spinor_local(&self, k: usize, fields: &Fields<R>) -> Result<[Block<R>; 3]> {
        let channels = self.with_grid(k, fields, |g| g.local.clone())?;
        let mut out = [
            Block::<R>::zeros(0, 0),
            Block::<R>::zeros(0, 0),
            Block::<R>::zeros(0, 0),
        ];
        for (axis, to) in out.iter_mut().enumerate() {
            let parts: Vec<Block<R>> = channels.iter().map(|g| g[axis].clone()).collect();
            *to = pauli_sum(&parts)?;
        }
        Ok(out)
    }

    /// The kinetic-density term (P6) for a spinor: the meta-GGA operator of each Pauli channel of `v_tau`
    /// (`tau_cross`), combined like the local potential's (`pauli_sum`).
    pub(super) fn spinor_kinetic(&self, k: usize, fields: &Fields<R>) -> Result<[Block<R>; 3]> {
        let (blocks, _) = fields.kinetic.as_ref().ok_or_else(|| {
            invalid("crystal gradient: the meta-GGA term needs the fields' v_tau")
        })?;
        let mut channels = Vec::with_capacity(blocks.len());
        for v in blocks {
            channels.push(self.with_samples(k, |s| tau_cross(self.ctx, self.inputs.grid, s, v))?);
        }
        let mut out = [
            Block::<R>::zeros(0, 0),
            Block::<R>::zeros(0, 0),
            Block::<R>::zeros(0, 0),
        ];
        for (axis, to) in out.iter_mut().enumerate() {
            let parts: Vec<Block<R>> = channels.iter().map(|g| g[axis].clone()).collect();
            *to = pauli_sum(&parts)?;
        }
        Ok(out)
    }

    /// Gives a spinor geometry its spin-orbit union projectors (every atom's, with `Projector::atom`
    /// the owner) and the radial couplings `D^SO` per `(atom, l)`. Empty couplings are a crystal
    /// whose spin-orbit matrix is zero (`B = 0`); the projections are still formed. Refused for a
    /// scalar request.
    pub fn with_spin_orbit(
        mut self,
        projectors: &'a [Projector],
        couplings: &BTreeMap<(usize, usize), mandacaru_models::spin_orbit::Coupling>,
    ) -> Result<Self> {
        if !self.layout.request.spinor {
            return Err(invalid(
                "crystal gradient: spin-orbit projectors belong to a spinor request",
            ));
        }
        let found = mandacaru_models::spin_orbit::channels(
            self.ctx,
            &labels(projectors),
            couplings,
            false,
        )?;
        let b = matrix_at::<R>(&operator(self.ctx, projectors.len(), &found)?);
        let owner = self.layout.row_owner[..self.functions].to_vec();
        let operator = SpinOrbit::new(
            b,
            owner,
            projectors.iter().map(|p| p.atom).collect(),
            self.layout.atoms,
        )?;
        self.spin_orbit = Some(SpinOrbitData {
            projectors,
            operator,
        });
        self.same_spin_orbit()?;
        Ok(self)
    }

    pub(super) fn spin_orbit_data(&self) -> Result<&SpinOrbitData<'a, R>> {
        self.spin_orbit.as_ref().ok_or_else(|| {
            Error::Unsupported("this geometry provider carries no spin-orbit projectors".into())
        })
    }

    /// With both the SCF crystal and the spin-orbit data present: `h^SO(k)` of the force's
    /// projections and operator is the matrix the crystal diagonalizes with, at every k-point.
    /// The force then differentiates the crystal's own spin-orbit term (a wrong coupling table,
    /// projector list or ordering would otherwise differentiate another matrix).
    pub(super) fn same_spin_orbit(&mut self) -> Result<()> {
        let (Some((crystal, _)), Some(so)) = (&self.scf, &self.spin_orbit) else {
            return Ok(());
        };
        let mut worst = (0f64, 0f64, 0f64);
        for (k, point) in crystal.points.iter().enumerate() {
            let c = R::from_geometry(self.spin_orbit_table()?.value(self.kpoint(k)?)?);
            let ours = so.operator.matrix(&c);
            let Some(theirs) = &point.spin_orbit else {
                return Err(invalid(
                    "crystal gradient: the SCF spinor crystal carries no spin-orbit matrix",
                ));
            };
            if theirs.shape() != ours.shape() {
                return Err(invalid(
                    "crystal gradient: spin-orbit matrix shapes disagree",
                ));
            }
            let size = |x: &Complex<R>| x.re.report().hypot(x.im.report());
            let peak = theirs.iter().map(size).fold(0f64, f64::max);
            let gap = (&ours - theirs).iter().map(size).fold(0f64, f64::max);
            // The floor below which a block is numerically zero in `R`: [`BLOCK_ZERO`], or what the
            // cancellation of the products `c^+ B c` leaves at 64 epsilons of `R` of their size (the two
            // matrices are formed by different routes: each product and sum rounds in `R`).
            let size_b = so.operator.operator().iter().map(size).fold(0f64, f64::max);
            let size_c = c.iter().map(size).fold(0f64, f64::max);
            let floor = BLOCK_ZERO.max(64.0 * R::EPS.report() * size_b * size_c * size_c);
            if gap > worst.0 {
                worst = (gap, peak, floor);
            }
            if gap > block_tolerance::<R>() * peak && gap > floor {
                return Err(invalid(format!(
                    "crystal gradient: the spin-orbit matrix of k-point {k} differs from the \
                     crystal's by {gap:.3e} (peak {peak:.3e})"
                )));
            }
        }
        self.ties.spin_orbit_gap = worst.0;
        self.ties.spin_orbit_peak = worst.1;
        self.ties.spin_orbit_floor = worst.2;
        self.ties.spin_orbit_gate = block_tolerance::<R>();
        Ok(())
    }
}
