"""Projection-based embedding as the reference of a quantum run.

``Mandacaru(method="vqe", embedding={...})`` solves the Kohn-Sham problem of the whole system, splits
it into an active subsystem and its environment, and hands the Hamiltonian of the active subsystem,
embedded in the environment, to the quantum solver. The partition, the projector and the Hamiltonian
are in Rust (``mandacaru_molecular::embedding``); this mixin of :class:`~mandacaru.Mandacaru` hands
the option to it, keeps its diagnostics, and runs the solver once per determinant of a near-degenerate
open shell.
"""

from .. import _native
from ..results import CalculationResult


class EmbeddingMixin:
    def _init_embedding(self, opts):
        """The ``embedding`` option validated in Rust (``None`` when it is not given); the diagnostics of
        a run are ``None`` until it is made."""
        self._embedded, self._embedded_alternatives, self._embedding = None, [], _native.embedding_spec(opts, self._capabilities.quantum)

    def _embedded_mean_field(self, geometry, particles):
        """The Kohn-Sham environment, and the Hamiltonian of the active subsystem embedded in it, as the reference of a quantum run."""
        if geometry.moment_vectors is not None:
            raise ValueError("embedding runs on collinear Kohn-Sham states: noncollinear moments are not supported")
        if (spinor := self._has_spin_orbit_dataset(geometry)) and not self._basis_spec.get("spin_orbit"):
            raise NotImplementedError("embedding with spin-orbit datasets is not available: a spin-orbit molecule is embedded in the NAO basis")
        if self._scf_options.get("smearing") is not None or self._scf_options.get("smearing_ha") is not None:
            raise NotImplementedError("embedding requires integer orbital occupations (smearing is not supported)")
        spec = self._embedding
        with self._stage("mean-field SCF (builds the two-body integrals)"):
            self.native_reference = self.integrals.kohn_sham(spec["xc"], particles, spinor=spinor, unrestricted=particles[0] != particles[1] or self._unrestricted or spec["reference"] == "uks", **self._scf_options)
        with self._stage("embedding: partition, projector and active-subsystem Hamiltonian"):
            model, self._embedded_alternatives, self._embedded = self.native_reference.embedded_model(spec, two_body_truncation=None if self._two_body_representation == "dense" else self._two_body_truncation_ha, **self._scf_options)
        return CalculationResult(
            method=self.method, context=self.context, reference=self.native_reference, integrals=self.integrals,
            mapping=self._mapping, two_body=(self._two_body_representation, self._two_body_truncation_ha),
            atomic_units=self._atomic_units, dispersion=self._dispersion(geometry), model=model,
        )

    def _require_embedding_route(self, route):
        """An embedding is a quantum method's reference: it runs on a molecule or on a Gamma-point supercell."""
        if self._embedding is not None and route not in ("molecular_quantum", "periodic_quantum", "supplied_quantum"):
            raise NotImplementedError("embedding is a quantum method's reference: it runs on a molecule or on a Gamma-point supercell")

    def _quantum_over_candidates(self, reference, initial_parameters, callback):
        """The quantum run, once per determinant of a near-degenerate embedded open shell (the Hamiltonian is one, the reference differs; a symmetry-adapted run cannot leave its determinant's irrep): the lowest final energy wins and runs last."""
        models = [] if self._embedded is None else [reference._model, *self._embedded_alternatives]
        if not models[1:]:
            return self._quantum(reference, initial_parameters, callback)
        energies = []
        for model in models:
            reference._model = model
            result = self._quantum(reference, initial_parameters, callback)
            energies.append(result.energy_hartree)
        winner = _native.embedding_select(self._embedded, energies)
        if models[winner] is not models[-1]:
            reference._model = models[winner]
            result = self._quantum(reference, initial_parameters, callback)
        return result
