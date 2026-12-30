//! Projection-based embedding theory: a subsystem A treated by one method inside an environment B
//! treated by density functional theory (Manby, Stella, Goodpaster and Miller, 2012), with the
//! Huzinaga projector in place of the level-shift one (Hegely, Nagy, Kallay; Chulhai and
//! Goodpaster, 2017).
//!
//! The converged Kohn-Sham state of the whole system is split by [`Partition`]: its occupied
//! orbitals are localized shell by shell ([`localize`]) and assigned to A or B by their weight
//! on the active region. The embedding potential `v_emb = F[gamma_A + gamma_B] - F[gamma_A]` and
//! the projector `P_B = -(F gamma_B S + S gamma_B F)` ([`operators`], [`potential`]) make the
//! embedded operator of A, `h + v_emb + P_B`. Solved with the same functional that describes B,
//! it returns the whole system exactly ([`subsystem`], DFT-in-DFT); solved by a wavefunction
//! method over the active orbitals ([`hamiltonian`]) it gives the WF-in-DFT energy
//! `E = E_WF[Psi_A] + E[gamma_A + gamma_B] - E[gamma_A] + sum_s Tr[(gamma_A^WF,s - gamma_A^s) v_emb^s]`.
//!
//! The matrices are those of the mean-field code, in the orthonormal frame where `S = 1`; every
//! formula takes the metric `S` explicitly. The k-point hooks are in [`bloch`].
pub mod bloch;
pub mod gradient;
pub mod hamiltonian;
pub mod image_exchange;
pub mod localize;
mod multipliers;
pub mod operators;
pub mod partition;
pub mod potential;
pub mod spec;
mod spinor;
pub mod subsystem;

pub use gradient::{relaxed_embedded_densities, EmbeddedResponse};
pub use hamiltonian::{
    ActiveOptions, EmbeddedHamiltonian, HamiltonianReport, Swap, NEAR_DEGENERACY,
};
pub use localize::{LocalizationFrame, Localizer, PipekMezey, Population, Spade};
pub(crate) use multipliers::{conjugate_gradient, localization_multipliers};
pub use operators::{
    build_projector, complement_basis, huzinaga, identity_metric, manby_miller, Matrix,
    ProjectorKind, DEFAULT_LEVEL_SHIFT,
};
pub use partition::{
    Partition, PartitionReport, Reference, Region, Selection, SelectionRecord, Shell, SpinKind,
};
pub use potential::EmbeddingPotential;
pub use spec::{EmbeddedProblem, EmbeddingSpec, ReferenceKind};
pub(crate) use spinor::spinor_localization_multipliers;
pub use spinor::{relaxed_embedded_spinor_densities, SpinorRecord};
pub use subsystem::EmbeddedState;

use crate::real::MolecularReal;
use crate::{MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_math::Result;

/// The settings of an embedding.
#[derive(Clone, Debug)]
pub struct EmbeddingOptions {
    pub region: Region,
    /// The localizer, by name ([`localize::LOCALIZERS`]).
    pub localizer: String,
    /// The population analysis the localizer and the assignment use.
    pub population: Population,
    /// A localized orbital belongs to A when its weight on the region is at least this
    /// (Pipek-Mezey; SPADE cuts at a gap unless `selection` says otherwise).
    pub threshold: f64,
    /// An orbital or electron count for the active region (SPADE only), or [`Selection::Auto`].
    pub selection: Selection,
    /// The projector enforcing orthogonality to the environment (`huzinaga` or `manby-miller`).
    pub projector: ProjectorKind,
}

impl EmbeddingOptions {
    /// Atoms `active_atoms` of the geometry, Pipek-Mezey with Lowdin populations, threshold 0.5,
    /// Huzinaga projector.
    pub fn atoms(active_atoms: Vec<usize>) -> Self {
        Self {
            region: Region::Atoms(active_atoms),
            localizer: "pipek-mezey".to_string(),
            population: Population::Lowdin,
            threshold: 0.5,
            selection: Selection::Auto,
            projector: ProjectorKind::Huzinaga,
        }
    }
}

/// A system partitioned into A and B with its embedding potential: everything a solver of A needs.
#[derive(Clone, Debug)]
pub struct Embedding<R: MolecularReal> {
    pub functional: String,
    pub kind: SpinKind,
    pub partition: Partition<R>,
    pub potential: EmbeddingPotential<R>,
    /// The overlap of the frame the matrices are in (the identity for the orthonormal frame).
    pub metric: Matrix<R>,
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Partition the converged Kohn-Sham `state` of these integrals as `options` say and evaluate
    /// the embedding potential and the Huzinaga projector at that partition.
    pub fn embed(&self, state: &MeanField<R>, options: &EmbeddingOptions) -> Result<Embedding<R>> {
        let reference = Reference::from_mean_field(state)?;
        self.embed_reference(&reference, options)
    }

    /// [`Self::embed`] of a converged restricted open-shell state.
    pub fn embed_roks(
        &self,
        state: &crate::roks::RoksState<R>,
        options: &EmbeddingOptions,
    ) -> Result<Embedding<R>> {
        self.embed_reference(&Reference::from_roks(state)?, options)
    }

    /// The embedding of the partition whose A is `active` (one orthonormal block of orbitals of
    /// the orthonormal frame per shell of `reference`: [`Partition::from_active`]); `region` names
    /// the atoms that carry A for the buffer and the exchange's image terms.
    pub fn embed_active(
        &self,
        reference: &Reference<R>,
        region: Region,
        active: &[nalgebra::DMatrix<R>],
        name: &'static str,
    ) -> Result<Embedding<R>> {
        self.embed_active_with_projector(reference, region, active, name, ProjectorKind::Huzinaga)
    }

    /// [`Self::embed_active`] with an explicit projector choice (`Huzinaga` or `ManbyMiller`).
    pub fn embed_active_with_projector(
        &self,
        reference: &Reference<R>,
        region: Region,
        active: &[nalgebra::DMatrix<R>],
        name: &'static str,
        projector: ProjectorKind,
    ) -> Result<Embedding<R>> {
        let frame = LocalizationFrame::from_integrals(self);
        let metric = identity_metric::<R>(self.m());
        let partition = Partition::from_active(&frame, reference, &region, active, name, &metric)?;
        let potential = EmbeddingPotential::new_with_projector(
            self,
            &reference.functional,
            &partition,
            &metric,
            projector,
        )?;
        Ok(Embedding {
            functional: reference.functional.clone(),
            kind: reference.kind,
            partition,
            potential,
            metric,
        })
    }

    /// [`Self::embed`] of the occupied manifolds `reference` of any collinear state.
    pub fn embed_reference(
        &self,
        reference: &Reference<R>,
        options: &EmbeddingOptions,
    ) -> Result<Embedding<R>> {
        let frame = LocalizationFrame::from_integrals(self);
        let rows = options.region.rows(&frame)?;
        let localizer = localize::localizer::<R>(&options.localizer, options.population, &rows)?;
        let metric = identity_metric::<R>(self.m());
        let partition = Partition::new(
            &frame,
            reference,
            &options.region,
            localizer.as_ref(),
            &options.selection,
            options.threshold,
            &metric,
        )?;
        let potential = EmbeddingPotential::new_with_projector(
            self,
            &reference.functional,
            &partition,
            &metric,
            options.projector,
        )?;
        Ok(Embedding {
            functional: reference.functional.clone(),
            kind: reference.kind,
            partition,
            potential,
            metric,
        })
    }
}

impl<R: MolecularReal> Embedding<R> {
    /// The embedded Kohn-Sham problem of A ([`EmbeddingPotential::solve`]).
    pub fn solve_embedded(
        &self,
        integrals: &MolecularIntegrals<R>,
        options: &ScfOptions,
    ) -> Result<EmbeddedState<R>> {
        self.potential
            .solve(integrals, &self.partition, self.kind, options)
    }

    /// The total energy (Hartree, nuclear repulsion included) of the whole system that the
    /// embedded Kohn-Sham state of A gives: the DFT-in-DFT energy.
    pub fn dft_in_dft_energy(
        &self,
        integrals: &MolecularIntegrals<R>,
        state: &EmbeddedState<R>,
    ) -> R {
        let electrons = self.partition.report.n_a.iter().sum::<usize>()
            + self.partition.report.n_b.iter().sum::<usize>();
        self.potential.electronic_energy(state, &self.partition) + integrals.nuclear_for(electrons)
    }
}
