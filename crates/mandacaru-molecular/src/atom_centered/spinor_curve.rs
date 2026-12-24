//! The point fields of the noncollinear exchange-correlation kernel along a curve of the density,
//! for the excited-state gradient of a spinor reference: the potentials and fluxes of the four
//! channels and the energy per unit volume, at the reference ([`SpinorXcKernel::ground_fields`]),
//! their first derivative ([`SpinorXcKernel::first_fields`]) and the `t^2` coefficient
//! ([`SpinorXcKernel::second_fields`]); the fields of `D + t change` to second order are
//! `ground + t first + t^2 second`.
use super::engine::{column_scaled, Engine};
use super::kernel::{fields_at, SpinorXcKernel};
use super::spinor::XcFields;
use crate::invalid;
use mandacaru_math::{gemm::real_product, Result};
use mandacaru_models::{grid_xc::GridReal, noncollinear_gga::Partials};
use nalgebra::DMatrix;

impl<R: GridReal> SpinorXcKernel<R> {
    fn empty_xc(&self, n: usize) -> XcFields<R> {
        XcFields {
            energy: R::ZERO,
            density: vec![R::ZERO; n],
            potential: vec![vec![R::ZERO; n]; 4],
            flux: (0..4)
                .map(|_| std::array::from_fn(|_| vec![R::ZERO; if self.gradient { n } else { 0 }]))
                .collect(),
            tau: vec![],
        }
    }

    fn store_partials(&self, out: &mut XcFields<R>, g: usize, p: &Partials<R>) {
        out.potential[0][g] = p.n;
        for a in 0..3 {
            out.potential[a + 1][g] = p.m[a];
        }
        if self.gradient {
            for i in 0..3 {
                out.flux[0][i][g] = p.flux_n[i];
                for a in 0..3 {
                    out.flux[a + 1][i][g] = p.flux_m[i][a];
                }
            }
        }
    }

    /// The potentials, fluxes and energy density of the reference itself.
    pub(crate) fn ground_fields(&self, engine: &Engine<R>) -> Result<XcFields<R>> {
        let mut out = self.empty_xc(engine.grid.len());
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, _)) = entry else {
                continue;
            };
            let p = R::noncollinear_point(&self.point, fields)?;
            self.store_partials(&mut out, g, &p);
            out.density[g] = p.energy;
        }
        Ok(out)
    }

    /// The first derivative along the change `change` (four AO channel matrices, real,
    /// symmetric) of the potentials and fluxes (the kernel's action) and of the energy density
    /// (the partials against the change of the fields).
    pub(crate) fn first_fields(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
    ) -> Result<XcFields<R>> {
        let n = engine.grid.len();
        if self.points.len() != n || change.len() != 4 {
            return Err(invalid("the kernel and the grid disagree in size"));
        }
        let (drho, dslope) = engine.channel_fields(change, self.gradient);
        let mut out = self.empty_xc(n);
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, tape)) = entry else {
                continue;
            };
            let delta = fields_at(&drho, &dslope, self.gradient, g);
            let p = R::noncollinear_slope(&self.point, tape, fields, &delta)?;
            self.store_partials(&mut out, g, &p);
            let ground = R::noncollinear_point(&self.point, fields)?.to_array();
            out.density[g] = ground
                .iter()
                .zip(delta.to_array())
                .map(|(a, b)| *a * b)
                .sum();
        }
        Ok(out)
    }

    /// The `t^2` coefficient (half the second change) of the potentials and fluxes along the
    /// change, and of the energy density (half the kernel's action against the change).
    pub(crate) fn second_fields(
        &self,
        engine: &Engine<R>,
        change: &[DMatrix<R>],
    ) -> Result<XcFields<R>> {
        let n = engine.grid.len();
        if self.points.len() != n || change.len() != 4 {
            return Err(invalid("the kernel and the grid disagree in size"));
        }
        let (drho, dslope) = engine.channel_fields(change, self.gradient);
        let mut out = self.empty_xc(n);
        let half = R::constant(0.5);
        for (g, entry) in self.points.iter().enumerate() {
            let Some((fields, tape)) = entry else {
                continue;
            };
            let delta = fields_at(&drho, &dslope, self.gradient, g);
            let p = R::noncollinear_second(&self.point, fields, &delta)?;
            self.store_partials(&mut out, g, &p);
            let slope = R::noncollinear_slope(&self.point, tape, fields, &delta)?.to_array();
            out.density[g] = half
                * slope
                    .iter()
                    .zip(delta.to_array())
                    .map(|(a, b)| *a * b)
                    .sum::<R>();
        }
        Ok(out)
    }

    /// The channel matrices (AO frame, one per Pauli channel) of the potentials and fluxes of
    /// `fields`, as [`Self::apply`] assembles its own.
    pub(crate) fn channel_matrices(
        &self,
        engine: &Engine<R>,
        fields: &XcFields<R>,
    ) -> Vec<DMatrix<R>> {
        let weighted = |f: &[R]| -> Vec<R> {
            f.iter()
                .zip(&engine.grid.weight)
                .map(|(v, w)| *v * *w)
                .collect()
        };
        (0..4)
            .map(|c| {
                let mut v = engine.matrix_of(&fields.potential[c]);
                if self.gradient {
                    for i in 0..3 {
                        let part = real_product(
                            &column_scaled(&engine.phi, &weighted(&fields.flux[c][i])),
                            &engine.dphi[i].transpose(),
                        );
                        v += &part + part.transpose();
                    }
                }
                v
            })
            .collect()
    }
}
