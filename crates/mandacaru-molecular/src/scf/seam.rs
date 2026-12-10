//! The state side of the supercell seam (`integrals::seam`): a state in the scalar `R` as the
//! float64-typed [`MeanField`] the float64 supercell engine takes, every number widened exactly.
//! It outlives the float32 bridge (`scf/widen.rs`): the three hooks of the seam call it until the
//! engine is generic in the scalar.
use super::*;

fn wide<R: MolecularReal>(matrix: &Matrix<R>) -> Matrix<f64> {
    matrix.map(|v| Complex::new(v.re.widen(), v.im.widen()))
}

fn wide_rows<R: MolecularReal>(rows: &[Vec<R>]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row| row.iter().map(|v| v.widen()).collect())
        .collect()
}

fn round<R: MolecularReal>(matrix: &Matrix<f64>) -> Matrix<R> {
    matrix.map(|v| Complex::new(R::constant(v.re), R::constant(v.im)))
}

fn round_rows<R: MolecularReal>(rows: &[Vec<f64>]) -> Vec<Vec<R>> {
    rows.iter()
        .map(|row| row.iter().map(|&v| R::constant(v)).collect())
        .collect()
}

impl MeanField<f64> {
    /// A state of the float64 engine in the scalar `R`, every number rounded once (the seam's
    /// way back: the model of the state is not carried, the Hubbard report and the periodic
    /// reference are shared).
    pub(crate) fn rounded_state<R: MolecularReal>(
        &self,
        context: &mandacaru_math::Context,
    ) -> Result<MeanField<R>> {
        let m = self.model_orbitals.nrows();
        Ok(MeanField {
            method: self.method,
            electronic_energy: R::constant(self.electronic_energy),
            reference_energy: R::constant(self.reference_energy),
            converged: self.converged,
            iterations: self
                .iterations
                .iter()
                .map(|step| Iteration {
                    iteration: step.iteration,
                    energy: R::constant(step.energy),
                    delta: step.delta.map(R::constant),
                    residual: R::constant(step.residual),
                })
                .collect(),
            particles: self.particles,
            energies: round_rows(&self.energies),
            coefficients: self.coefficients.iter().map(round).collect(),
            densities: self.densities.iter().map(round).collect(),
            occupations: round_rows(&self.occupations),
            entropy_energy: R::constant(self.entropy_energy),
            smearing_width: self.smearing_width.map(R::constant),
            aufbau_inversion: self.aufbau_inversion.map(R::constant),
            natural_occupations: self
                .natural_occupations
                .iter()
                .map(|&v| R::constant(v))
                .collect(),
            model_orbitals: round(&self.model_orbitals),
            frame_error: self.frame_error.clone(),
            frame_adapted: self.frame_adapted,
            model: Mutex::new(None),
            kramers_pairing: R::constant(self.kramers_pairing),
            functional: self.functional.clone(),
            hartree_energy: R::constant(self.hartree_energy),
            xc_energy: R::constant(self.xc_energy),
            hubbard_energy: self.hubbard_energy.map(R::constant),
            hubbard: self.hubbard.clone(),
            projection: self.projection.clone(),
            periodic_reference: self.periodic_reference.clone(),
            _memory: context.reserve(product(&[2 * m, 2 * m, 16, 24])?)?,
        })
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// This state with every number widened exactly. The model of the state is not carried (the
    /// float64-typed object forms its own on first use); the Hubbard report and the periodic
    /// reference are shared.
    pub(crate) fn widened_state(
        &self,
        context: &mandacaru_math::Context,
    ) -> Result<MeanField<f64>> {
        let m = self.model_orbitals.nrows();
        Ok(MeanField {
            method: self.method,
            electronic_energy: self.electronic_energy.widen(),
            reference_energy: self.reference_energy.widen(),
            converged: self.converged,
            iterations: self
                .iterations
                .iter()
                .map(|step| Iteration {
                    iteration: step.iteration,
                    energy: step.energy.widen(),
                    delta: step.delta.map(|v| v.widen()),
                    residual: step.residual.widen(),
                })
                .collect(),
            particles: self.particles,
            energies: wide_rows(&self.energies),
            coefficients: self.coefficients.iter().map(wide).collect(),
            densities: self.densities.iter().map(wide).collect(),
            occupations: wide_rows(&self.occupations),
            entropy_energy: self.entropy_energy.widen(),
            smearing_width: self.smearing_width.map(|v| v.widen()),
            aufbau_inversion: self.aufbau_inversion.map(|v| v.widen()),
            natural_occupations: self.natural_occupations.iter().map(|v| v.widen()).collect(),
            model_orbitals: wide(&self.model_orbitals),
            frame_error: self.frame_error.clone(),
            frame_adapted: self.frame_adapted,
            model: Mutex::new(None),
            kramers_pairing: self.kramers_pairing.widen(),
            functional: self.functional.clone(),
            hartree_energy: self.hartree_energy.widen(),
            xc_energy: self.xc_energy.widen(),
            hubbard_energy: self.hubbard_energy.map(|v| v.widen()),
            hubbard: self.hubbard.clone(),
            projection: self.projection.clone(),
            periodic_reference: self.periodic_reference.clone(),
            _memory: context.reserve(product(&[2 * m, 2 * m, 16, 24])?)?,
        })
    }
}
