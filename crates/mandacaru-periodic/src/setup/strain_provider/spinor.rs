//! The spinor half of the strain provider: the doubled frame the contraction runs in, the
//! Pauli sum of the local term's channel tangents, and the spin-orbit union projectors with the
//! operator `B` they are contracted with.
//!
//! The frame is the force engine's ([`crate::gradient::spinor`]); this file only builds
//! it for the strain. Every spin-diagonal tangent is `I2 x dM` (the strain acts on space only,
//! `T (x) I2`), the local term is `sum_a sigma_a x dV^a` over the one (time-reversal) or four
//! Pauli channels of the potential, the spin-orbit projections stay in the scalar frame.
use super::{ProjectionTable, StrainSetup};
use crate::{
    gradient::matrix_at, gradient::spin_orbit::operator, gradient::spinor::doubled,
    gradient::spinor::doubled_layout, gradient::Layout, gradient::Matrix as Block,
    gradient::SpinOrbit, invalid, real::PeriodicReal, setup::provider::Operators,
    setup::pulay::Matrix, setup::spheres::Projector, setup::spin_orbit::labels,
};
use mandacaru_math::{Error, Real, Result};
use std::collections::BTreeMap;

/// The spin-orbit union projectors of every atom and the operator over them.
pub(super) struct SpinOrbitData<'a, R: Real> {
    pub projectors: &'a [Projector],
    pub operator: SpinOrbit<R>,
}

/// The layout and operators the contraction reads: the doubled frame for a spinor request, the
/// scalar description itself otherwise.
pub(super) fn frame_of<R: Real>(
    layout: Layout,
    operators: Operators<R>,
) -> Result<(Layout, Operators<R>)> {
    if !layout.request.spinor {
        return Ok((layout, operators));
    }
    let operators = Operators {
        blocks: operators.blocks.iter().map(doubled).collect(),
        augmentation: doubled(&operators.augmentation),
        ion_operator: doubled(&operators.ion_operator),
    };
    Ok((doubled_layout(&layout)?, operators))
}

impl<'a, R: PeriodicReal> StrainSetup<'a, R> {
    /// `I2 x a` for a spinor, `a` itself otherwise, from a float64 geometry matrix rounded once.
    pub(super) fn frame(&self, a: Matrix) -> Block<R> {
        let a = R::from_geometry(a);
        if self.layout.request.spinor {
            doubled(&a)
        } else {
            a
        }
    }

    pub(super) fn spin_orbit_table(&self) -> Result<&ProjectionTable> {
        self.projections.spin_orbit(
            self.ctx,
            self.inputs.shells,
            self.lattice(),
            self.spin_orbit_data()?.projectors,
        )
    }

    /// Gives a spinor geometry its spin-orbit union projectors (every atom's, with
    /// `Projector::atom` the owner) and the radial couplings `D^SO` per `(atom, l)`. Empty
    /// couplings are a crystal whose spin-orbit matrix is zero (`B = 0`); the projections are still
    /// formed. Refused for a scalar request.
    pub fn with_spin_orbit(
        mut self,
        projectors: &'a [Projector],
        couplings: &BTreeMap<(usize, usize), mandacaru_models::spin_orbit::Coupling>,
    ) -> Result<Self> {
        if !self.layout.request.spinor {
            return Err(invalid(
                "crystal stress: spin-orbit projectors belong to a spinor request",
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
        Ok(self)
    }

    pub(super) fn spin_orbit_data(&self) -> Result<&SpinOrbitData<'a, R>> {
        self.spin_orbit.as_ref().ok_or_else(|| {
            Error::Unsupported("this strain provider carries no spin-orbit projectors".into())
        })
    }
}
