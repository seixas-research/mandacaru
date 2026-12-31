//! A state in the other scalar: every number taken exactly into float64 and rounded once into the
//! target (a problem of another precision than its reference runs in the problem's).
use super::*;

impl<R: MolecularReal> MeanField<R> {
    /// This state in the scalar `S`: every number taken exactly into float64 and rounded once into
    /// `S`. The model of the state is not carried (the new state forms its own on first use); the
    /// Hubbard report and the periodic reference are shared.
    pub fn converted<S: MolecularReal>(
        &self,
        context: &mandacaru_math::Context,
    ) -> Result<MeanField<S>> {
        let to = |v: R| S::constant(v.widen());
        let matrix = |m: &Matrix<R>| -> Matrix<S> { m.map(|c| Complex::new(to(c.re), to(c.im))) };
        let rows = |rows: &[Vec<R>]| -> Vec<Vec<S>> {
            rows.iter()
                .map(|row| row.iter().map(|&v| to(v)).collect())
                .collect()
        };
        let m = self.model_orbitals.nrows();
        Ok(MeanField {
            method: self.method,
            electronic_energy: to(self.electronic_energy),
            reference_energy: to(self.reference_energy),
            converged: self.converged,
            iterations: self
                .iterations
                .iter()
                .map(|step| Iteration {
                    iteration: step.iteration,
                    energy: to(step.energy),
                    delta: step.delta.map(to),
                    residual: to(step.residual),
                })
                .collect(),
            particles: self.particles,
            energies: rows(&self.energies),
            coefficients: self.coefficients.iter().map(matrix).collect(),
            densities: self.densities.iter().map(matrix).collect(),
            occupations: rows(&self.occupations),
            entropy_energy: to(self.entropy_energy),
            smearing_width: self.smearing_width.map(to),
            raised: Raised {
                residual: self.raised.residual.map(|(a, b)| (to(a), to(b))),
                multigrid: self.raised.multigrid,
            },
            aufbau_inversion: self.aufbau_inversion.map(to),
            natural_occupations: self.natural_occupations.iter().map(|&v| to(v)).collect(),
            model_orbitals: matrix(&self.model_orbitals),
            frame_error: self.frame_error.clone(),
            frame_adapted: self.frame_adapted,
            frame_unresolved: self.frame_unresolved,
            model: Mutex::new(None),
            kramers_pairing: to(self.kramers_pairing),
            functional: self.functional.clone(),
            hartree_energy: to(self.hartree_energy),
            xc_energy: to(self.xc_energy),
            hubbard_energy: self.hubbard_energy.map(to),
            hubbard: self.hubbard.clone(),
            projection: self.projection.clone(),
            grid_wedge: self.grid_wedge.clone(),
            // The crystal reference of a supercell is of the scalar of its setup: the
            // integrals of a supercell are not carried to another scalar, so no state is.
            periodic_reference: None,
            solvation: self.solvation.clone(),
            sic: self.sic.clone(),
            _memory: context.reserve(product(&[2 * m, 2 * m, 16, 24])?)?,
        })
    }
}
