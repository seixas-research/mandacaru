"""Result views over native-owned scientific states."""

from __future__ import annotations
import os
import numpy as np
from functools import cached_property
from . import _native


def _raw_view(key, default=None, doc=None):
    """A read-only property: ``key`` of the native result, or ``default``."""
    return property(lambda self: self._raw.get(key, default), doc=doc)


class CalculationResult:
    def __init__(
        self,
        *,
        method,
        context,
        reference=None,
        integrals=None,
        problem=None,
        raw=None,
        periodic=None,
        crystal=None,
        mapping="jordan_wigner",
        active_space=None,
        two_body=("dense", None),
        atomic_units=False,
        solver=None,
        model=None,
        profile=None,
        dispersion=None,
    ):
        self.method = method
        self.solver = solver
        self.context = context
        self._reference = reference
        self._integrals = integrals
        self._problem = problem
        self.periodic = periodic
        self._crystal = crystal
        self._raw = reference.snapshot() if raw is None else raw
        self._model = model
        self._profile = profile
        self._mapping = mapping
        self._active_space = active_space
        # (representation, truncation in Hartree) of the active-space Hamiltonian's two-body part.
        self._two_body = two_body
        self.energy_unit = "Ha" if atomic_units else "eV"
        self._dispersion = dispersion

    @property
    def dispersion(self):
        """Native dispersion correction result dict, or None if no dispersion was applied."""
        return self._dispersion

    @property
    def reference(self):
        return self._reference

    @cached_property
    def solvation(self):
        """The implicit-solvent terms of a run with ``solvent=``
        (:class:`~mandacaru.analysis.solvation.Solvation`), or ``None`` without a solvent."""
        from .analysis.solvation import Solvation

        au = self.energy_unit == "Ha"
        if self.periodic is not None:
            raw = self.periodic.solvation(atomic_units=au)
            return None if raw is None else Solvation(raw)
        if "solvation" in self._raw and self._raw["solvation"] is not None:
            return Solvation(self._raw["solvation"])
        if self._reference is not None and hasattr(self._reference, "solvation"):
            raw = self._reference.solvation(atomic_units=au)
            return None if raw is None else Solvation(raw)
        return None

    @property
    def success(self):
        return bool(self._raw.get("converged", self._raw.get("success", False)))

    @property
    def converged(self):
        return self.success

    def _in_unit(self, value_ha):
        """``value_ha`` (Hartree, a float or an array) in the result's energy unit, in Rust."""
        return _native.to_user_units(value_ha, "energy", atomic_units=self.energy_unit == "Ha")

    def _total(self, parts, total):
        """``total`` in Hartree from ``parts`` and the dispersion, composed and summed in Rust."""
        ts = None if self._dispersion is None else self._dispersion.get("energy_ha", 0.0)
        if ts is None and len(parts) == 1:
            return parts[0]
        return _native.dispersion_total([float(p) for p in parts], total, ts)

    @property
    def energy_hartree(self):
        if self._reference is not None and self._problem is None:
            dh_scaled = self._raw.get("double_hybrid", {}).get("mp2_scaled_ha", 0.0)
            parts = [self._raw["electronic_energy"], self._raw["nuclear_repulsion"], self._raw.get("excitation", 0.0), dh_scaled]
        elif "energies_ha" in self._raw:
            parts = [float(self._raw["energies_ha"][0])]
        else:
            parts = [self._raw.get("energy_ha", self._raw.get("extrapolated_energy", self._raw.get("energy")))]
        return self._total(parts, "energy")

    def scaled_zora(self):
        """Scaled-ZORA levels and total-energy correction (Hartree) of a ``relativity="scalar"`` NAO state; forces follow the unscaled ZORA energy."""
        return self._raw["scaled_zora"] if "scaled_zora" in self._raw else self._reference.scaled_zora()

    def in_units(self, units):
        if units == "Ha":
            return self.energy_hartree
        if units == "eV":
            return _native.to_user_units(self.energy_hartree, "energy")
        raise ValueError("energy units must be Ha or eV")

    @property
    def hubbard_energy(self):
        """The on-site DFT+U energy in the result's energy unit; ``None`` without DFT+U."""
        value = self._raw.get("hubbard_energy")
        if value is None:
            value = self._raw.get("hubbard_energy_hartree")
        if value is None and isinstance(pw := self._raw.get("plane_wave_basis"), dict):
            value = pw.get("hubbard_energy_hartree")
        return value if value is None else self._in_unit(value)

    #: The energies of a DFT+U shell: the key of the result view and of the native view.
    _HUBBARD_ENERGIES = (("U", "u"), ("J", "j"), ("U_eff", "u_eff"), ("energy", "energy"))

    @property
    def hubbard(self):
        """The DFT+U shells of a periodic or molecular run, one dictionary per atom, or ``None``.

        ``atom``, ``symbol``, ``l`` (``"s"``, ``"p"``, ``"d"``, or ``"f"``), ``U``, ``J``,
        ``U_eff`` and the shell's ``energy`` in the result's energy unit, the occupation matrices
        ``n`` (``spins x (2l+1) x (2l+1)``, Hermitian, in the basis of complex harmonics ordered
        ``m = -l..l``) with their ``trace`` per spin, ``sphere_fraction`` (the PAW reference
        wave norm fraction inside the augmentation sphere), and ``projector`` (``"raw"`` or
        ``"orthonormal"``). With ``projector="raw"``, ``n`` is the sphere-truncated PAW
        partial-wave projection (below 1 for a filled shell); with ``projector="orthonormal"``,
        ``n`` uses Löwdin $S^{-1/2}$-orthonormalized projectors ($0 \\le n \\le 1$).
        """
        shells = self._raw.get("hubbard")
        if shells is None:
            return None
        out = []
        for s in shells:
            if "shell" in s:
                out.append(dict(
                    atom=s["atom"], symbol=s["symbol"], l=s["shell"],
                    **{name: self._in_unit(s[f"{key}_ha"]) for name, key in self._HUBBARD_ENERGIES},
                    trace=np.array(s["trace"]), n=s["n"].copy(),
                    sphere_fraction=s.get("sphere_fraction"), projector=s.get("projector", "raw"),
                    **({"U_source": s["U_source"]} if "U_source" in s else {}),
                ))
            else:
                u_ha, j_ha = float(s.get("u_hartree", 0.0)), float(s.get("j_hartree", 0.0))
                u_eff_ha = float(s.get("u_eff_hartree", u_ha))
                occ = np.asarray(s.get("occupations", ()), dtype=float)
                out.append(dict(
                    atom=s["atom"], symbol=s["symbol"], l=s["l"],
                    U=self._in_unit(u_ha), J=self._in_unit(j_ha), U_eff=self._in_unit(u_eff_ha),
                    energy=self._in_unit(float(s.get("energy_hartree", 0.0))),
                    trace=np.asarray(s.get("trace", ()), dtype=float), n=occ,
                    sphere_fraction=None, projector=s.get("projector", "orthonormal"),
                ))
        return out

    @property
    def free_energy_hartree(self):
        if "free_energy" not in self._raw:
            return self.energy_hartree
        return self._total([self._raw["free_energy"]], "free_energy")

    @property
    def free_energy_ev(self):
        return _native.to_user_units(float(self.free_energy_hartree), "energy")

    @property
    def double_hybrid(self):
        """Double-hybrid SCF + post-SCF MP2 breakdown in the result's energy unit, or ``None``."""
        dh = self._raw.get("double_hybrid")
        if dh is None:
            return None
        return {"hybrid_scf_energy": self._in_unit(dh["hybrid_scf_energy_ha"]), "mp2_correlation": self._in_unit(dh["correlation_energy"]), "mp2_os_correlation": self._in_unit(dh["os_energy"]), "mp2_ss_correlation": self._in_unit(dh["ss_energy"]), "mp2_scale": dh["mp2_scale"], "mp2_scaled_energy": self._in_unit(dh["mp2_scaled_ha"]), "total_energy": self._in_unit(dh["total_energy_ha"])}

    @property
    def optimal_energy(self):
        return self.in_units(self.energy_unit)

    @property
    def energy_error(self):
        """The shot-noise standard error of the energy, in the energy unit (Rust, from the counts
        with the in-basis covariances); ``None`` without shots: a state-vector energy has none."""
        error = self._raw.get("energy_error_ha")
        return None if error is None else self._in_unit(error)

    @property
    def energy_error_reason(self):
        """Why a shot run reports no ``energy_error`` (a basis past the classical limit of the
        covariance products); ``None`` when it reports one or measured no shots."""
        return self._raw.get("energy_error_reason")

    @property
    def energies(self):
        values = np.asarray(
            self._raw.get("energies_ha", [self.energy_hartree]), dtype=float
        )
        return self._in_unit(values)

    @property
    def states(self):
        return self._problem.expand_state(np.ascontiguousarray(self._raw["states"])) if "states" in self._raw else self.state()

    @property
    def _reference_hartree(self):
        return (
            self.energy_hartree
            if self._reference is not None and self._problem is None
            else self._raw.get("reference_ha", self.energy_hartree)
        )

    @property
    def reference_energy(self):
        return self._in_unit(self._reference_hartree)

    @property
    def correlation_energy(self):
        return _native.to_user_units(_native.difference(self.energy_hartree, self._reference_hartree), "energy", atomic_units=self.energy_unit == "Ha")

    @property
    def scf(self):
        return self._reference if self._reference is not None else self.periodic

    @property
    def optimal_parameters(self):
        return np.array(self._raw.get("parameters", []), copy=True)

    @property
    def num_parameters(self):
        return len(self._raw.get("parameters", []))

    @property
    def operators(self):
        return list(self._raw.get("operators", []))

    optimizer_steps = _raw_view("optimizer_steps", 0)

    @property
    def num_evaluations(self):
        return len(self._raw.get("history_ha", []))

    @property
    def completed(self):
        """Whether execution completed; separate from convergence certification."""
        return bool(self._raw.get("completed", True))

    @property
    def architecture(self):
        return tuple(self._raw.get("indices", ()))

    @property
    def optimal_cost(self):
        return self._in_unit(self._raw.get("optimal_cost_ha", self.energy_hartree))

    @property
    def best_energy(self):
        return self._in_unit(self._raw.get("best_energy_ha", self.energy_hartree))

    @property
    def final_energy(self):
        return self._in_unit(self._raw.get("final_energy_ha", self.energy_hartree))

    @property
    def best_energy_operators(self):
        indices = self._raw.get("best_energy_indices", self._raw.get("indices", ()))
        labels = self._problem.pool_labels
        return [labels[i] for i in indices]

    @property
    def best_energy_parameters(self):
        return np.array(self._raw.get("best_energy_parameters", self._raw.get("parameters", ())), copy=True)

    @property
    def final_operators(self):
        indices = self._raw.get("final_indices", self._raw.get("indices", ()))
        labels = self._problem.pool_labels
        return [labels[i] for i in indices]

    @property
    def final_parameters(self):
        return np.array(self._raw.get("final_parameters", self._raw.get("parameters", ())), copy=True)

    @property
    def acceptance_by_move(self):
        return {name: tuple(counts) for name, counts in self._raw.get("acceptance_by_move", {}).items()}

    num_architectures = _raw_view("num_architectures", 0)

    num_screenings = _raw_view("num_screenings", 0)

    @property
    def replica_swaps(self):
        """``(accepted, attempted)`` replica exchanges of a search with ``replicas > 1``; else ``None``."""
        swaps = self._raw.get("swap_acceptance")
        return None if swaps is None else tuple(swaps)

    @property
    def proposal_ready(self):
        return self._raw.get("proposal_ready", False)

    @property
    def proposal_reason(self):
        return self._raw.get("proposal_reason")

    @property
    def exxdiv_treatment(self):
        return self._raw.get("exxdiv_treatment", "none")

    @property
    def transfer(self):
        return dict(self._raw.get("transfer", {}))

    @cached_property
    def steps(self):
        from types import SimpleNamespace

        rows = []
        for source in self._raw.get("chain_steps", ()):
            row = dict(source)
            for field in ("source_energy", "energy", "source_cost", "cost",
                          "delta_energy", "delta_cost", "temperature"):
                row[field] = self._in_unit(row[field])
            row["current"] = row["proposed"] if row["accepted"] else row["source"]
            row["current_energy"] = row["energy"] if row["accepted"] else row["source_energy"]
            rows.append(SimpleNamespace(**row))
        return tuple(rows)

    @property
    def final_max_gradient(self):
        return self._raw.get("final_max_gradient", 0.0)

    @property
    def optimizer_failures(self):
        """Inner minimizations that did not certify convergence."""
        if "optimizer_failures" in self._raw:
            return list(self._raw["optimizer_failures"])
        failures = [
            (step, row[6])
            for step, row in enumerate(self._raw.get("iterations", ()), 1)
            if not row[5]
        ]
        seed = self._raw.get("seed_relaxation")
        if seed is not None and not seed["success"]:
            failures.insert(0, ("transferred sequence", seed["message"]))
        return failures

    @cached_property
    def iterations(self):
        from types import SimpleNamespace
        from .analysis.states import SolverView

        labels = self._problem.pool_labels if self._problem is not None else []
        output = []
        errors = self._raw.get("iteration_energy_errors_ha") or ()
        for position, row in enumerate(self._raw.get("iterations", ())):
            index, energy, gradient, steps, evaluations, success, message, count = row
            error = errors[position] if position < len(errors) else None
            metrics = None
            if self._profile is True or (self._profile is None and self._problem.num_qubits <= 12):
                metrics = SolverView(self._problem, {"indices": self._raw["indices"][:count]}, None, True).metrics
            label = labels[index]
            output.append(
                SimpleNamespace(
                    operator_label=label,
                    pool_index=index,
                    operator_kind=label.split("(")[0],
                    max_gradient=gradient,
                    energy=self._in_unit(energy),
                    energy_error=None if error is None else self._in_unit(error),
                    num_parameters=count,
                    cnot_count=None if metrics is None else metrics.cnot_count,
                    depth=None if metrics is None else metrics.depth,
                    metrics=metrics,
                    optimizer_steps=steps,
                    num_evaluations=evaluations,
                    success=success,
                    message=message,
                )
            )
        return tuple(output)

    @property
    def num_operators(self):
        return len(self._raw.get("indices", []))

    @property
    def pruned_operators(self):
        """``(growth step, label)`` of every operator ``prune=True`` removed; empty otherwise."""
        return [(int(step), str(label)) for step, label in self._raw.get("pruned", [])]

    @property
    def metrics(self):
        if self.solver is None:
            raise ValueError("circuit metrics require a quantum result")
        return self.solver.metrics

    @property
    def excitation_energies(self):
        return _native.energy_level_differences([float(e) for e in self.energies])[0]

    @property
    def num_particles(self):
        if self._crystal is not None:
            return self.periodic.electron_counts
        return (
            tuple(self._raw["num_particles"])
            if self._problem is None
            else tuple(self._problem.num_particles)
        )

    @property
    def n_spatial_orbitals(self):
        if self._crystal is not None:
            return self._crystal.n_orbitals
        return (
            self._integrals.n_orbitals
            if self._problem is None
            else self._problem.n_spatial_orbitals
        )

    embedding = _raw_view("embedding", doc="The diagnostics of a projection-based embedding run (partition, electron counts and spin of each side, orthogonality residual, energies), or None.")

    @property
    def timings(self):
        return {
            "memory_peak_bytes": self.context.memory_peak_bytes,
            "solve_seconds": self._raw.get("elapsed_seconds", 0.0),
            "termination": self._raw.get(
                "message", "converged" if self.success else "not converged"
            ),
        }

    @property
    def hamiltonian(self):
        """Explicit request for the transformed molecular Hamiltonian."""
        if self._reference is None:
            raise ValueError("a molecular reference is required for integral export")
        if self._model is None:
            representation, truncation = self._two_body
            if self._active_space is None and representation == "dense":
                model = self._reference.model
            else:
                import json

                # The double-factorized representation of the whole space is the active
                # space of every orbital, frozen none.
                model = self._reference.active_model(
                    json.dumps(self._active_space or {}),
                    representation=representation, truncation=truncation)
            self._model = model
        return self._model

    def qubit_hamiltonian(self, mapping=None):
        mapping = self._mapping if mapping is None else mapping
        if self._problem is not None:
            if mapping != self._problem.mapping:
                raise ValueError("mapping disagrees with the native quantum problem")
            return self.context.pauli_operator(
                self._problem.num_qubits, self._problem.hamiltonian_terms
            )
        return self.hamiltonian.operator(mapping)

    def save_hamiltonian(self, path, *, mapping=None, format=None):
        """Write the molecular Hamiltonian as a native qubit-Hamiltonian file.

        ``format`` is ``"json"`` or ``"parquet"``; ``None`` follows the path
        (``.parquet`` and ``.pq`` write Parquet) and falls back to JSON. Both
        formats carry the same document, including the native term groups
        that Trotterized runs read back.
        """
        from .core.serialization import (EXTENSION_FORMATS, resolve_format,
                                         warn_extension_mismatch)

        mapping = self._mapping if mapping is None else mapping
        path = os.fspath(path)
        if format is None:
            extension = os.path.splitext(path)[1].lower()
            format = EXTENSION_FORMATS.get(extension, "json")
        format = resolve_format(format)
        warn_extension_mismatch(path, format, stacklevel=2)
        # The native model owns the document (its term groups included) and
        # writes it in either format directly, with no staged JSON file.
        if format == "json":
            self.hamiltonian.save(path, mapping=mapping)
        else:
            self.hamiltonian.save_parquet(path, mapping=mapping)
        return path

    def as_quantum_problem(self):
        """Export native molecular orbitals and the physical many-electron Hamiltonian."""
        model = self.hamiltonian
        return {
            "hamiltonian": model.operator(self._mapping),
            "n_spatial_orbitals": model.n_spatial_orbitals,
            "num_particles": tuple(model.num_particles),
            "mapping": self._mapping,
        }

    def _molecular_gamma(self, *, state=0):
        if self._problem is not None and self._raw.get("state_kind") == "none":
            raise ValueError(
                "a shot-based run builds no state vector (its Hamiltonian, pool and observables "
                "are Pauli operators measured on the device), so it has no density matrices or "
                "orbitals to read; run with shots=0 for the state"
            )
        if self.scf is None or (self.periodic is None and self._integrals is None):
            raise ValueError("molecular fields require the calculation's retained basis and orbitals")
        if self._problem is None:
            if state != 0:
                raise IndexError("a mean-field calculation has one state")
            return {}
        states = self._raw.get("state", self._raw.get("states"))
        if np.ndim(states) == 1:
            if state != 0:
                raise IndexError("this calculation has one state")
        else:
            states = states[state]
        gamma, _ = self._problem.rdms(np.ascontiguousarray(states), two_body=False)
        return {"gamma": gamma, "model": self.hamiltonian}

    def _molecular_observables(self, *, state=0, **options):
        gamma = self._molecular_gamma(state=state)  # its refusals come before the reference lookup
        return self.scf.observables(**gamma, **options)

    def _native_grid(self, grid=None, grid_spacing=None):
        from . import _native
        from .analysis.fields import SamplingGrid

        if isinstance(grid, SamplingGrid):
            grid = grid.native
        elif grid is not None and not isinstance(grid, _native.SpatialGrid):
            grid = _native.SpatialGrid(
                grid.shape,
                [float(grid.X.flat[0]), float(grid.Y.flat[0]), float(grid.Z.flat[0])],
                np.ascontiguousarray(grid.step),
                periodic=grid.periodic,
            )
        return _native.sampled_grid(self._integrals, grid, grid_spacing)

    def partial_charges(self, method="bader", *, state=0, grid=None, interpolate=True, grid_spacing=None):
        """Partition electron density into atomic partial charges (Bader, Hirshfeld, or Voronoi) in Rust.

        ``grid`` or ``grid_spacing`` (Angstrom) set the grid Bader basins are traced on
        (default: the calculation's output grid, 0.2 Angstrom for ``NAO``)."""
        if self.periodic is not None and grid_spacing is None:
            return self.periodic.partial_charges(method, interpolate=interpolate)
        return self._reference.partial_charges(
            method, grid=self._native_grid(grid, grid_spacing), interpolate=interpolate, **self._molecular_gamma(state=state))

    def magnetic_moments(self, *, grid=None):
        """Per-atom magnetic moments (in Bohr magnetons) from Hirshfeld spin-density partitioning and PAW spheres."""
        if self.periodic is not None:
            return np.asarray(self.periodic.magnetic_moments(), dtype=float)
        geom = getattr(self, "_geometry", None)
        return np.asarray(self._reference.magnetic_moments(grid=self._native_grid(grid)), dtype=float) if self._reference is not None else np.zeros(len(geom.numbers) if geom is not None else 0, dtype=float)

    def natural_orbitals(self, *, state=0):
        """Spin-summed natural orbitals diagonalized in Rust, in occupation order."""
        from .analysis.fields import NaturalOrbitals

        return NaturalOrbitals(**self._molecular_observables(state=state))

    def volumetric_field(self, quantity="density", index=0, *, state=0, component="auto", grid=None, grid_spacing=None):
        """Sample a molecular density, density difference, natural orbital, kinetic energy density
        or ELF in Rust.

        ``"kinetic_energy_density"`` (Hartree per cubic Bohr) and ``"elf"`` (dimensionless) are
        fields of a mean-field state's orbitals: ``method="dft"`` (or ``"rhf"``, ``"uhf"``).
        A correlated method raises ``ValueError`` naming them, a two-component reference and a
        crystal (it has no volumetric field yet) ``NotImplementedError``.

        Sampled on ``grid``, or on a grid of ``grid_spacing`` Angstrom; the default is the
        calculation's output grid (0.2 Angstrom for ``NAO``, whose integrals are
        atom-centered; else the integration grid).
        """
        from .analysis.fields import SamplingGrid, VolumetricField

        values = self._molecular_observables(
            state=state, grid=self._native_grid(grid, grid_spacing), quantity=quantity,
            index=index, component=component)
        orbital = quantity == "natural_orbital"
        return VolumetricField(
            quantity=quantity,
            data=values["data"],
            grid=SamplingGrid(values["grid"]),
            numbers=np.asarray(values["numbers"]),
            positions=np.asarray(values["positions"]),
            charges=np.asarray(values["charges"], dtype=float),
            units=values["units"],
            integral=values["integral"],
            norm=values["norm"],
            n_electrons=values["n_electrons"],
            context=self.context,
            index=index if orbital else None,
            occupation=values["occupations"][index] if orbital else None,
            component=values["component"],
            augmentation_charge=values["augmentation_charge"],
        )

    def mp2_natural_orbitals(self):
        from .analysis.correlation import MP2Result

        return MP2Result(**self.hamiltonian.mp2())

    def scf_state(self, mapping=None):
        if self._problem is not None:
            if mapping is not None and mapping != self._problem.mapping:
                raise ValueError("mapping disagrees with the quantum problem")
            return self._problem.state([], indices=[], trotter=True)
        if self._reference is None:
            raise ValueError("no mean-field reference was retained")
        return self._reference.state(self._mapping if mapping is None else mapping)

    def reference_state(self, mapping=None):
        return self.scf_state(mapping)

    def forces(self, *, internal=False, project_translation=False, root=0):
        """Forces in eV/Angstrom, analytic.

        A variational state (single-state or subspace eigenstate ``root``, PAW-LCAO and NAO only) is
        differentiated with the response of its orbitals (canonical Hartree-Fock, MP2 natural
        orbitals, one CPHF solve) and the Lagrangian (Z-vector) correction of its residual
        parameter gradient; ``force_details`` reports ``stationarity``,
        ``parameter_gradient_norm``, ``z_vector_norm`` and the Hessian solve. A stationary
        mean-field state's gradient, all-electron or PAW-LCAO, is analytic, and ``force_details``
        names the scheme and the stationarity of the state it differentiated.
        """
        states = self._raw.get("states") if self._problem is not None else None
        n_roots = 1 if states is None else len(states)
        if type(root) is not int or root not in range(n_roots):
            raise ValueError(f"invalid root {root!r} (requires nonnegative index inside subspace range)")
        if self._problem is not None:
            if "execution" in self._raw:
                if self._raw.get("embedding") is not None:
                    raise NotImplementedError(
                        "analytic forces of a projection-based embedded quantum state measured on a device are not implemented"
                    )
                driver = getattr(self, "_device", lambda: None)()
                if self._reference is None or self._model is None or driver is None:
                    raise ValueError("device forces need the molecular reference and the calculator that ran the circuit")
                from .integrations.device_forces import device_force

                if not hasattr(self, "_device_forces"):
                    self._device_forces = {}
                if bool(internal) not in self._device_forces:
                    self._device_forces[bool(internal)] = device_force(self, driver, internal)
                gradient, details = self._device_forces[bool(internal)]
                self.force_details = dict(details)
                if project_translation and not internal:
                    gradient = self.context.remove_force_translation(np.ascontiguousarray(gradient))
                return _native.to_user_units(np.ascontiguousarray(gradient, dtype=float), "gradient_to_force",
                                             plus=self._dispersion_forces())
            if self._reference is None or self._model is None or not (states is not None or "state" in self._raw):
                raise ValueError("variational forces need a molecular state, model, and retained reference")
            cache = self.__dict__.setdefault("_gradient_cache", {})
            key = (bool(internal), root)
            if key not in cache:
                common = dict(internal=internal, indices=[int(i) for i in self._raw["indices"]],
                              parameters=np.ascontiguousarray(self._raw["parameters"], dtype=float),
                              product_form=self.solver.ansatz.product_form)
                cache[key] = (
                    self._reference.quantum_subspace_gradient(
                        self._problem, self._model, [float(w) for w in self._raw["weights"]],
                        np.ascontiguousarray(states[root]), **common)
                    if states is not None else
                    self._reference.quantum_gradient(
                        self._problem, self._model, np.ascontiguousarray(self._raw["state"]), **common))
            gradient = cache[key]["gradient"]
            self.force_details = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in cache[key].items()}
        elif self.periodic is not None:
            # The analytic crystal force of the Rust engine (Hartree/Bohr), converted once here.
            if not hasattr(self, "_crystal_forces"):
                self._crystal_forces = self.periodic.forces()
            return _native.to_user_units(
                np.ascontiguousarray(self._crystal_forces, dtype=float), "force",
                plus=self._dispersion_forces())
        elif self._reference is None:
            raise ValueError("stationary forces require a native mean-field state")
        else:
            cached = getattr(self, "_molecular_forces_gradient", None)
            if cached is None:
                stationary = self._reference.gradient()
                cached = (
                    np.ascontiguousarray(stationary["gradient"], dtype=float),
                    {
                        key: value for key, value in stationary.items()
                        if not isinstance(value, np.ndarray)
                    },
                )
                self._molecular_forces_gradient = cached
            gradient, self.force_details = cached
        if project_translation and not internal:
            gradient = self.context.remove_force_translation(np.ascontiguousarray(gradient))
        return _native.to_user_units(
            np.ascontiguousarray(gradient, dtype=float), "gradient_to_force",
            plus=self._dispersion_forces())

    def _dispersion_forces(self):
        """The dispersion forces (eV/Angstrom) a result adds to its own, or ``None``."""
        if self._dispersion is not None and "forces_ev_angstrom" in self._dispersion:
            return np.ascontiguousarray(self._dispersion["forces_ev_angstrom"], dtype=float)
        return None

    def _dispersion_stress(self):
        """The dispersion stress (user units, 3x3) a crystal result adds to its own, or ``None``.

        A crystal result whose dispersion record has no stress (saved before the TS strain
        derivative existed) raises rather than report the stress without it."""
        record = self._dispersion or {}
        if "stress_ha_bohr3" not in record or record["stress_ha_bohr3"] is None:
            if self._dispersion is not None and self.periodic is not None and record.get("method", "ts") == "ts":
                raise NotImplementedError(
                    "this result's Tkatchenko-Scheffler dispersion record carries no stress (it was "
                    "saved before the dispersion stress existed): recompute the crystal for its stress")
            return None
        return _native.to_user_units(
            np.ascontiguousarray(record["stress_ha_bohr3"], dtype=float), "stress")

    def stress(self, voigt=True):
        """Stress tensor in eV/Angstrom^3 (ASE Voigt order ``[xx, yy, zz, yz, xz, xy]`` by default, or 3x3).

        The analytic stress of the Rust engine at the pins of the crystal (node counts, ion width,
        basis): ``sigma = (g + g^T) / (2 Omega)`` with ``g_ab = dF/d eps_ab``, the sign ASE uses.
        With ``vdw="ts"`` the strain derivative of the dispersion energy is added (its C6 are the
        free-atom ones, so it is the derivative of that energy).
        """
        if not hasattr(self, "_crystal_stress"):
            from .integrations.bloch import supercell_stress
            self._crystal_stress = self.periodic.stress()["sigma"] if self.periodic is not None else supercell_stress(self)
        return np.array(
            _native.to_user_units(
                np.ascontiguousarray(self._crystal_stress, dtype=float),
                "stress",
                plus=self._dispersion_stress(),
                voigt=bool(voigt),
            ),
            copy=True,
        )

    def snapshot(self, *, include_hamiltonian=False):
        if self._reference is not None and self._problem is None:
            raw = self._reference.snapshot(include_hamiltonian=include_hamiltonian)
        else:
            raw = {
                k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
                for k, v in self._raw.items()
            }
        if self._dispersion is not None:
            raw["dispersion"] = self._dispersion
        return raw

    def state(self):
        if "state" in self._raw:
            return self._problem.expand_state(np.ascontiguousarray(self._raw["state"]))
        if "states" in self._raw:
            return self._problem.expand_state(np.ascontiguousarray(self._raw["states"]))
        return self.scf_state()
