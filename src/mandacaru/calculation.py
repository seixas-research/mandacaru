"""ASE calculator and user interface for Rust-owned calculations."""

from __future__ import annotations

import atexit
import contextlib
import copy
import inspect
import json
import operator
import os
import time
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError

from . import _native, hubbard, spinor_pool
from .integrations import filter_cap, nao_crystal, plane_wave_analysis, plane_waves, transfer as xfer
from .integrations.attached_atoms import WeakAttachedAtoms
from .integrations.embedding import EmbeddingMixin
from .integrations.ase_properties import ASEProperties
from .resources import CalculationResources, parse_parallelization
from .results import CalculationResult
from .specifications import METHODS, basis_specification
from .structure import geometry_value
from .units import to_bohr

DEFAULT_METHOD = "adapt-vqe"
OPERATOR_POOLS = tuple(_native.OPERATOR_POOLS)
ANSATZ_NAMES = tuple(_native.ANSATZ_NAMES)
TWO_BODY_METHODS = tuple(_native.TWO_BODY_METHODS)
STABLE_METHODS = tuple(METHODS)


def _close_log_at_exit(reference):
    calculator = reference()
    if calculator is not None:
        calculator._write_summary_at_exit()


class Mandacaru(EmbeddingMixin, ASEProperties, Calculator):
    """ASE calculator with scientific state and numerical algorithms owned by Rust.

    Attach directly with ``atoms.calc = Mandacaru(...)``, or call ``run(Geometry(...))``
    with a standalone geometry. Lengths given to the calculator are in Angstrom and
    energies reported through ASE are in eV; ``CalculationResult`` reports eV unless
    ``atomic_units=True``.

    Every constructor parameter and default is documented in the options reference
    (``docs/source/reference/options.md``); the available methods are listed in
    ``docs/source/reference/methods.md``.
    """

    def __init__(
        self, method=DEFAULT_METHOD, *,
        atoms=None, hamiltonian=None, n_spatial_orbitals=None, num_particles=None, hamiltonian_format=None,
        basis="NAO", grid_spacing=0.2, precision="float64", grid=None, parallelization=None, resources=None,
        xc=None, vdw=None, spin=False, unrestricted=False, charge=0, n_electrons=None, scf_options=None,
        optimizer=None, mapping=None, active_space=None, embedding=None,
        load_hamiltonian=None, save_hamiltonian=None, native_model=None,
        checkpoint=None, checkpoint_every=None, resume=None,
        transfer=False, transfer_threshold=0.9, transfer_steps=None, transfer_temperature=None,
        transfer_from=None, update_between_geometries=False, adaptive_exploration=False,
        pool=None, ansatz="uccsd", trotter=False, include_singles=True, sector=None, sparse=False, taper=False,
        convergence=None, max_iterations=50, quenching=True, tetris=False, prune=False,
        weights=None, num_states=2, atomic_units=False, trace=False, txt=None, gradient="analytic", profile=None,
        execute_circuits=None, backend_provider=None, device="AER_simulator", shots=0,
        backend_options=None, measurement_budget=None, measurement_scheme="qwc", symmetry_verification=False,
        max_steps=None, min_length=0, max_length=20, move_weights=None, temperature=None, length_penalty=0.0,
        warm_start=True, replace_start="zero", screen_insertions=0,
        proposal_temperature=0.1, position_temperature=0.5,
        proposal="gradient", proposal_model=None, record=None, seed=None, replicas=1, replica_spacing=2.0,
        early_reject=False, screen_hamiltonian_terms=None, strip_zero_operators=False, carry_hessian=False,
        kinetic="spectral", two_body=None, paw_dataset=None, project_translation="auto",
        kpts=None, crystal_orbitals="k-space", smearing=None, periodic_scf_options=None,
        eigensolver="auto", symmetry=True, hubbard_u=None, load_crystal=None, save_crystal=None, save_state=None, load_state=None,
        exxdiv_treatment=None, gygi_baldereschi=None, excited_state=None, mbd_beta=None, mbd_gradients=True, mbd_expansion=None, mbd_eigenvalue_remapping=True, mbd_kpts=None, mbd_r_sr_cut=None, mbd_n_freq=15, mbd_volume_ratios=None, mbd_params=None, solvent=None, solvent_optical_mode=None, electrolyte_conc=None, ionic_valence=None, electrolyte_temperature=None, pb_mode=None, ion_exclusion_scale=None, charge_analysis=None, electric_field=None, dipole_correction=False, sawtooth_center=None, sic=None):
        super().__init__()
        opts = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        # What `set` merges new options into: omit `atoms` so WeakAttachedAtoms keeps no strong cycle.
        self._constructor_options = {k: v for k, v in opts.items() if k != "atoms"}
        self.parameters = {
            k: v for k, v in self._constructor_options.items()
            if isinstance(v, (type(None), bool, int, float, str, list, tuple, dict))
        }
        defaults = {k: p.default for k, p in inspect.signature(Mandacaru.__init__).parameters.items() if p.default is not inspect.Parameter.empty}
        self._session = _native.Session(opts, defaults)
        self._method = self._session.method
        self._capabilities = METHODS[self._method]
        self._init_controls(opts)
        xc_norm, vdw_norm = _native.Session.parse_method(xc, vdw)
        self._init_resources_and_basis(opts, xc_norm, vdw_norm)
        self._init_solver_and_periodic(opts)
        if opts["transfer_from"] is not None:
            from .integrations.transfer import adopt

            adopt(self, opts["transfer_from"])

    def _init_controls(self, opts):
        from .backends.providers import normalize_provider

        self._execute_circuits = self._session.execution(opts, normalize_provider)
        self._precision, self._device, self._shots, self._profile = opts["precision"], opts["device"], opts["shots"], opts["profile"]
        self._quenching, self._tetris, self._prune = opts["quenching"], opts["tetris"], opts["prune"]
        xfer.configure(
            self, transfer=opts["transfer"], transfer_threshold=opts["transfer_threshold"],
            transfer_steps=opts["transfer_steps"], update_between_geometries=opts["update_between_geometries"], resume=opts["resume"],
            transfer_from=opts["transfer_from"],
        )
        self._pool, self._hva = self._session.ansatz(opts["mapping"], opts["pool"], opts["ansatz"], opts["sector"], opts["project_translation"])
        self._given, self._project_translation = (opts["pool"], opts["sector"]), opts["project_translation"]

    def _init_resources_and_basis(self, opts, xc, vdw_norm):
        from .pseudopotentials.families import lookup_family

        self._requested_charge = _native.Session.charge(opts["charge"])
        self._grid_spacing, self._charge = _native.Session.grid_spacing(opts["grid_spacing"]), self._requested_charge
        native_model, parallelization = opts["native_model"], opts["parallelization"]
        self._session.validate_supplied_sources(
            native_model is not None, bool(opts["resources"]), parallelization is not None,
            opts["load_hamiltonian"] is not None, opts["load_crystal"] is not None,
            opts["hamiltonian"] is not None, opts["n_spatial_orbitals"] is not None, opts["num_particles"] is not None, opts["active_space"] is not None,
        )
        layout = parse_parallelization(parallelization)
        if layout is not None:
            self._session.unavailable_levels(layout["kpts"], layout["bands"], xc)
        self.resources = CalculationResources(
            parallelization=parallelization, resources=opts["resources"],
            context=None if native_model is None else native_model.context,
        )
        self.context = self.resources.context
        self.provider = self.run_budget_exhausted = self._gradient_measurement = self._energy_measurement = None
        if self._execute_circuits or opts["backend_provider"] is not None:
            from .integrations.circuits import configure as configure_circuits

            configure_circuits(
                self, provider=opts["backend_provider"], device=opts["device"], shots=opts["shots"],
                options=opts["backend_options"], measurement_budget=opts["measurement_budget"],
            )
        elif opts["backend_options"] is not None or opts["measurement_budget"] is not None:
            raise ValueError("backend options require a circuit provider or device")
        basis = copy.deepcopy(opts["basis"])
        self._basis = basis
        # The plane-wave basis is a PAW basis (no all-electron specification): its own option parser.
        self._plane_waves = plane_waves.parse(basis, opts["grid"] is not None or opts["grid_spacing"] != inspect.signature(Mandacaru.__init__).parameters["grid_spacing"].default)
        family = None if self._plane_waves is not None else lookup_family(basis if isinstance(basis, str) else basis.get("name"))
        self._basis_spec, self._is_paw_nao = (None if (family is not None or self._plane_waves is not None) else basis_specification(basis)), (family is not None and family.name == "paw-nao")
        if opts["paw_dataset"] is not None:
            if self._basis_spec is not None:
                raise ValueError("paw_dataset applies to a PAW-LCAO basis")
            selected = {"name": basis} if isinstance(basis, str) else dict(basis)
            if "paw_dataset" in selected and selected["paw_dataset"] != opts["paw_dataset"]:
                raise ValueError("basis and calculator specify different PAW datasets")
            selected["paw_dataset"] = opts["paw_dataset"]
            self._basis = basis = selected
        if family is not None:
            family.validate_options({} if isinstance(basis, str) else {k: v for k, v in basis.items() if k != "name"})
        self._vdw, self._requested_xc, self._xc, self._mbd_options = vdw_norm, xc, ("lda" if xc is None else xc), _native.Session.mbd_options(xc=xc, vdw=vdw_norm, **{k: opts[k] for k in opts if k.startswith("mbd_")})
        self._basis_spec = json.loads(_native.nao_reference_functional(json.dumps(self._basis_spec), self._xc))
        self._requested_unrestricted = bool(opts["spin"] or opts["unrestricted"])
        self._unrestricted, self._n_electrons = self._requested_unrestricted, opts["n_electrons"]
        self._scf_options = dict(opts["scf_options"] or {}, **_native.Session.excited_state_options(opts["excited_state"]))
        self._mapping, self._requested_mapping = opts["mapping"] or "jordan_wigner", opts["mapping"]
        self._active_spec, self._explicit_grid, self._kinetic, self._loaded_two_body = opts["active_space"], opts["grid"], opts["kinetic"], None
        self._init_embedding(opts)
        (self._two_body_representation, self._two_body_truncation_ev, self._two_body_truncation_ha,
         self._two_body_tolerance_ev, self._cholesky_tolerance) = self._session.two_body(opts["two_body"])
        self._two_body_requested, self._two_body_fit = opts["two_body"] is not None, self._session.two_body_fit(opts["two_body"])
        self._load_hamiltonian, self._save_hamiltonian = opts["load_hamiltonian"], opts["save_hamiltonian"]
        # A supplied model holds the integrals of its orbitals, so an active space is chosen among
        # them here (the frozen core folded in); the model given is not changed.
        if native_model is not None and self._active_spec is not None:
            native_model = native_model.active_space(json.dumps(self._active_spec))
        self._user_supplied_model = native_model
        self._supplied_model, self._supplied_hamiltonian = native_model, opts["hamiltonian"]
        self._hamiltonian_orbitals, self._hamiltonian_particles = opts["n_spatial_orbitals"], opts["num_particles"]
        fmt = opts["hamiltonian_format"]
        if fmt is not None:
            from .core.serialization import resolve_format

            fmt = resolve_format(fmt)
        self._hamiltonian_format = fmt

    def _init_solver_and_periodic(self, opts):
        from .integrations import measurement_scheme as scheme_options, tapering

        self._checkpoint_path, self._resume_path = opts["checkpoint"], opts["resume"]
        self._checkpoint_every, self._scf_checkpoint = _native.Session.checkpoint_every(opts["checkpoint_every"], opts["checkpoint"]), _native.Session.scf_checkpoint(self._capabilities.quantum, opts["checkpoint"], opts["checkpoint_every"], opts["resume"])
        self._trotter = opts["trotter"] or self._hva is not None or self._execute_circuits or self._capabilities.solver == "search"
        self._include_singles = opts["include_singles"]
        self._taper = tapering.validate(opts["taper"], transfer=self._transfer, save_hamiltonian=opts["save_hamiltonian"])
        self._measurement_scheme = scheme_options.validate(
            opts["measurement_scheme"], execute_circuits=self._execute_circuits,
            hamiltonian=opts["hamiltonian"], load_hamiltonian=opts["load_hamiltonian"],
            mapping=opts["mapping"], taper=self._taper, hva=self._hva is not None,
        )
        self._sector, self._symmetry_sector = self._session.resolve_sector(
            opts["sector"], self._pool, self._hva is not None, float(self._shots), bool(self._transfer), None)
        self._sparse, self._max_growth = opts["sparse"], opts["max_iterations"]
        self._weights = _native.Session.state_weights(opts["num_states"], opts["weights"])
        self._convergence = dict({"gradient": 1e-3, "energy": 1e-3} if opts["convergence"] is None else opts["convergence"])
        self._atomic_units, self.trace, self.txt = opts["atomic_units"], opts["trace"], opts["txt"]
        self._search = self._search_geometry = None
        if self._capabilities.solver == "search":
            from .integrations.search import configure as configure_search

            configure_search(
                self, max_steps=200 if opts["max_steps"] is None else opts["max_steps"],
                min_length=opts["min_length"], max_length=opts["max_length"], move_weights=opts["move_weights"],
                temperature=opts["temperature"], length_penalty=opts["length_penalty"], warm_start=opts["warm_start"],
                replace_start=opts["replace_start"], screen_insertions=opts["screen_insertions"],
                proposal_temperature=opts["proposal_temperature"], position_temperature=opts["position_temperature"],
                proposal=opts["proposal"], record=opts["record"],
                seed=opts["seed"], proposal_model=opts["proposal_model"], replicas=opts["replicas"],
                replica_spacing=opts["replica_spacing"], early_reject=opts["early_reject"],
                screen_hamiltonian_terms=opts["screen_hamiltonian_terms"],
                strip_zero_operators=opts["strip_zero_operators"], carry_hessian=opts["carry_hessian"],
                transfer_temperature=opts["transfer_temperature"],
                adaptive_exploration=opts["adaptive_exploration"],
            )
        elif opts["max_steps"] is not None or opts["record"] is not None or opts["screen_insertions"] or opts["proposal_model"] is not None or opts["adaptive_exploration"]:
            raise ValueError("architecture-search controls require vasqa, valsqa, subspace-vasqa or subspace-valsqa")
        self._optimizer = self._session.optimizer(opts["optimizer"], opts["shots"], self._convergence)
        self._geometry = self._attached_atoms = self._force_grid = None
        self.integrals = self.native_reference = self.problem = self._solver_instance = None
        self.result = self.checkpoint = self._resume_lineage = self._basis_report = None
        self.results, self._stages, self._native_marks, self._exit_hook_armed = {}, {}, [], False
        load_crystal = opts["load_crystal"]
        self._load_crystal, self._save_crystal = load_crystal, opts["save_crystal"]
        self._save_state, self._load_state = opts["save_state"], opts["load_state"]
        _native.Session.state_files(self._save_state, self._load_state, opts["checkpoint"], opts["resume"])
        self._kpts_spec, self._crystal_orbitals = _native.Session.kpts(opts["kpts"]), _native.Session.crystal_orbitals(opts["crystal_orbitals"])
        self._periodic_options, self._molecular_smearing = dict(opts["periodic_scf_options"] or {}), {}
        eigensolver = _native.Session.eigensolver(opts["eigensolver"])
        if eigensolver is not None: self._periodic_options.setdefault("eigensolver", eigensolver)
        self._periodic_options.setdefault("switch_tolerance", 0.01)
        self._periodic_options["exxdiv_treatment"] = self._session.exchange_divergence(
            opts["exxdiv_treatment"], opts["gygi_baldereschi"], opts["periodic_scf_options"],
        )
        if load_crystal is None and self._periodic_options["exxdiv_treatment"] != "none":
            _native.Session.refuse_divergence_without_hybrid(self._periodic_options["exxdiv_treatment"], self._xc, periodic=True)
        self._periodic_symmetry = opts["symmetry"]
        self._solvent_options = {k: opts[k] for k in ("solvent", "solvent_optical_mode", "electrolyte_conc", "ionic_valence", "electrolyte_temperature", "pb_mode", "ion_exclusion_scale") if opts[k] is not None}
        self._charge_analysis, self._sic = opts["charge_analysis"], opts["sic"]
        ef_opts = {}
        for k in ("electric_field", "dipole_correction", "sawtooth_center"):
            v = opts[k]
            if v is not None and v is not False:
                ef_opts[k] = np.asarray(v, dtype=float).tolist() if k == "electric_field" else v
        self._electric_field_options = ef_opts
        if self._electric_field_options.get("electric_field") is not None:
            self._periodic_symmetry = False
        self._hubbard_u = hubbard.validate(opts["hubbard_u"], xc=self._xc, precision=opts["precision"])
        atoms = opts["atoms"]
        if atoms is not None:
            hubbard.require_crystal(self._hubbard_u, atoms.pbc, method=self._method)
        paw = None if load_crystal is not None else hubbard.paw_basis(self._hubbard_u, self._basis if self._plane_waves is None else plane_waves.dataset_basis(self._basis))
        if paw is not None and self._method != "dft" and self._embedding is not None:
            raise NotImplementedError("hubbard_u on the environment of an embedding is built for a NAO crystal; the PAW embedding has no +U")
        if atoms is not None:
            hubbard.check_atoms(self._hubbard_u, self.context, atoms, paw, self._xc)
            if self._method == "dft" and any(atoms.pbc):
                moments = atoms.get_initial_magnetic_moments()
                if moments is not None and moments.any():
                    self._unrestricted = True
        self._periodic_basis = self._basis
        plane_waves.validate(self, opts, atoms)
        self._periodic_two_body_requested = self._two_body_representation != "dense"
        self.options = {"memory_limit_bytes": self.context.memory_limit_bytes}
        smearing = _native.Session.smearing(opts["smearing"])
        if smearing is not None:
            self._periodic_options.update(smearing=smearing[0], width_ha=smearing[1])
            self._molecular_smearing = {"smearing": smearing[0], "width": smearing[1]}
        if atoms is not None:
            atoms.calc = self

    @property
    def solver(self):
        if getattr(self, "_solver_instance", None) is not None:
            return self._solver_instance
        if self.capabilities.quantum and hasattr(self, "_optimizer"):
            from .optimizers import Optimizer

            return SimpleNamespace(optimizer=Optimizer(
                method=self._optimizer["method"], maxiter=self._optimizer.get("maxiter", 300),
                tol=self._optimizer.get("tol", 1e-9),
            ))
        return None

    @solver.setter
    def solver(self, val): self._solver_instance = val

    spin = unrestricted = property(operator.attrgetter("_unrestricted"))
    method = property(operator.attrgetter("_method"))
    capabilities = property(operator.attrgetter("_capabilities"))
    xc = property(operator.attrgetter("_xc"))
    vdw = property(operator.attrgetter("_vdw"))
    @property
    def basis(self): return copy.deepcopy(self._basis)
    @property
    def implemented_properties(self): return self._session.implemented_properties(self._kinetic)

    @property
    def n_qubits(self):
        if self.problem is not None:
            return self.problem.num_qubits
        if self.result is None:
            m = self._hamiltonian_orbitals if self._hamiltonian_orbitals is not None else (None if self._supplied_model is None else self._supplied_model.n_spatial_orbitals)
            if m is not None:
                return _native.register_qubits(self._mapping, _native.spin_orbital_count(m))
            raise RuntimeError("run a calculation before requesting the register size")
        if self._active_spec is not None:
            return self.result.qubit_hamiltonian().num_qubits
        return _native.register_qubits(self._mapping, _native.spin_orbital_count(self.integrals.n_orbitals))

    @property
    def num_particles(self):
        if self.problem is not None:
            return tuple(self.problem.num_particles)
        if self.result is None:
            if self._hamiltonian_particles is not None:
                return tuple(self._hamiltonian_particles)
            if self._supplied_model is not None:
                return tuple(self._supplied_model.num_particles)
            raise RuntimeError("run a calculation before requesting electron counts")
        return self.result.num_particles

    def _grid(self, geometry):
        grid = self._force_grid if self._force_grid is not None else self._explicit_grid
        if grid is None or isinstance(grid, _native.SpatialGrid):
            return grid
        return _native.SpatialGrid(
            grid.shape, [float(grid.X.flat[0]), float(grid.Y.flat[0]), float(grid.Z.flat[0])],
            np.ascontiguousarray(grid.step), periodic=bool(grid.periodic),
        )

    def natural_orbitals(self, *, state=0):
        """Return native natural occupations and atomic/MO orbital coefficients."""
        if self.result is None:
            raise RuntimeError("run a calculation before requesting natural orbitals")
        return self.result.natural_orbitals(state=state)

    @plane_wave_analysis.routed(plane_wave_analysis.volumetric_field)
    def volumetric_field(self, quantity="density", index=0, *, state=0, component="auto", grid=None, grid_spacing=None):
        """Return a native sampled molecular field.

        The field is sampled on ``grid``, or on a grid of ``grid_spacing`` Angstrom; give at most
        one. The default is the calculation's output grid: for ``NAO``, whose integrals are
        atom-centered and ignore the constructor's ``grid_spacing``, a grid of 0.2 Angstrom (the
        cell's, or a box padded by 4 Angstrom around a molecule without a cell), else the
        integration grid.
        """
        if self.result is None:
            raise RuntimeError("run a calculation before requesting a molecular field")
        return self.result.volumetric_field(quantity, index, state=state, component=component,
                                            grid=grid, grid_spacing=grid_spacing)

    def write_cube(self, path, quantity="density", index=0, **options):
        """Sample a molecular field and write its cube file using Rust."""
        return self.volumetric_field(quantity, index, **options).write(path, format="cube")

    def _state_rdms(self, solver=None, psi=None, two_body=True):
        solver = self.solver if solver is None else solver
        if psi is None and hasattr(solver, "ansatz") and hasattr(solver, "result"):
            params = getattr(solver.result, "optimal_parameters", None)
            if params is None and isinstance(solver.result, dict):
                params = solver.result.get("parameters")
            if params is not None:
                psi = solver.ansatz.state(params)
        if psi is None:
            raise ValueError("solver has no converged state")
        problem = getattr(solver, "problem", None)
        if problem is not None and hasattr(problem, "rdms"):
            return problem.rdms(np.ascontiguousarray(psi, dtype=np.result_type(psi, np.complex64)), two_body=two_body)
        raise ValueError("problem has no rdms method")

    def finite_size_correction(self, scheme="mpc", *, state=None, shells=None):
        """Diagnostic finite-size corrections (``"mpc"``, ``"ccmh"``, ``"kzk"``) for periodic supercells.

        ``shells`` is the number of minimum-image translations (MPC) or of reciprocal shells (CCMH).
        """
        plane_waves.refuse_analysis(self)
        is_periodic = any(obj is not None and any(obj.pbc) for obj in (self._geometry, getattr(self, "_attached_atoms", None), getattr(self, "atoms", None)))
        solver = self.solver
        has_so = bool(self.integrals.has_spin_orbit) if (solver is not None and self.integrals is not None) else False
        scheme = self._session.validate_finite_size(str(scheme), is_periodic, has_so)
        if solver is None:
            raise RuntimeError("the calculation needs to be run before computing finite-size corrections; call get_potential_energy() first")
        if getattr(self, "_finite_size", None) is None:
            raise RuntimeError("the finite-size corrections need the many-body state of a periodic supercell (a quantum method on a crystal)")
        route, source = self._finite_size
        rdm1, rdm2 = self._state_rdms(solver, psi=state, two_body=True)
        options = dict(n_cells=getattr(self, "n_supercells", 1), shells=None if shells is None else int(shells),
                       energy_per_cell=_native.energy_to_hartree(float(self.results.get("energy", 0.0)), "Ha" if self._atomic_units else "eV"))
        if route == "crystal":
            values = _native.nao_finite_size(self.context, source, self._supplied_model, scheme, rdm1, rdm2, **options)
        else:
            values = _native.supercell_finite_size(source, has_so, scheme, rdm1, rdm2, **options)
        from .core.finite_size import CCMHCorrection, FiniteSizeCorrection, KZKCorrection

        record = {"mpc": FiniteSizeCorrection, "ccmh": CCMHCorrection, "kzk": KZKCorrection}[scheme]
        result = record(**values, energy_per_cell=options["energy_per_cell"])
        if result.warning:
            warnings.warn(result.warning, RuntimeWarning, stacklevel=2)
        return result

    @contextlib.contextmanager
    def _stage(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self._stages[name] = self._stages.get(name, 0.0) + time.perf_counter() - start

    def _mean_field(self, geometry, particles=None):
        """The mean-field reference of the run: the molecule's own integrals, or those of the supercell of a crystal (``particles`` given)."""
        if particles is None:
            with self._stage("integration: molecular integrals"):
                self.integrals = self._molecular_integrals(geometry)
            if (ef := self._electric_field_options.get("electric_field")) is not None:
                self.integrals.apply_electric_field([float(v) for v in ef])
            if self._solvent_options:
                self.integrals.apply_solvent(json.dumps(self._solvent_options))
            particles = self.integrals.particles(
                charge=self._charge, n_electrons=self._n_electrons,
                magnetic_moments=[float(m) for m in geometry.magnetic_moments],
            )
            self.context.release_freed_memory()
        if self._embedding is not None:
            if self._solvent_options:
                raise NotImplementedError("solvent with an embedding is built for a NAO crystal; the embedding of a molecule or of a PAW crystal has no reaction field")
            return self._embedded_mean_field(geometry, particles)
        with self._stage("mean-field SCF (builds the two-body integrals)"):
            route, arg = self._session.resolve_mean_field_route(
                geometry.moment_vectors is not None, bool(self._molecular_smearing),
                self._has_spin_orbit_dataset(geometry), (int(particles[0]), int(particles[1])), self._unrestricted, bool(self._scf_checkpoint),
            )
            wedge = self._session.wedge_scf_options(json.dumps(self._basis_spec), self._scf_options, self._periodic_symmetry)
            if self._solvent_options and self.method not in ("dft", "ghf") and arg == "ghf":
                raise NotImplementedError("a variational method on a spinor reference in an implicit solvent is not built: the response of the reaction field to the spinor orbitals is missing")
            if route == "spinor_noncollinear":
                self.native_reference = self.integrals.spinor_kohn_sham_noncollinear(
                    self.xc, geometry.moment_vectors.tolist(), charge=self._charge, n_electrons=self._n_electrons, **wedge, **self._molecular_smearing)
            elif route == "spinor_ks":
                self.native_reference = self.integrals.spinor_kohn_sham(self.xc, int(sum(particles)), **wedge, **self._molecular_smearing)
            elif route == "kohn_sham":
                self.native_reference = self.integrals.kohn_sham(self.xc, particles, unrestricted=(arg == "true"), sic=self._sic, fix_frame=(self.method != "dft" or self._active_spec is not None or bool(self._save_hamiltonian)), **wedge, **self._molecular_smearing)
            else:
                extra = {"moment_vectors": geometry.moment_vectors.tolist(), "charge": self._charge, "n_electrons": self._n_electrons} if arg == "ghf" and geometry.moment_vectors is not None else {}
                self.native_reference = self.integrals.mean_field(arg, particles, **self._scf_options, **extra, **self._scf_checkpoint)
        result = CalculationResult(
            method=self.method, context=self.context, reference=self.native_reference, integrals=self.integrals,
            mapping=self._mapping, active_space=self._active_spec,
            two_body=(self._two_body_representation, self._two_body_truncation_ha),
            atomic_units=self._atomic_units, dispersion=self._dispersion(geometry),
        )
        if self.method == "dft" and self.native_reference.converged:
            if dh_ac := next((f["double_hybrid"] for f in _native.functional_table() if f["name"] == self.xc), None):
                with self._stage("post-SCF MP2"):
                    result._raw["double_hybrid"] = self.integrals.kohn_sham_mp2(self.native_reference, scale=float(dh_ac))
        return result

    def _dispersion(self, geometry, *, periodic=None):
        if self._vdw == "ts": return self.context.tkatchenko_scheffler(geometry.native(), self.xc)
        return self.context.mbd(geometry.native(), self.xc, self._mbd_options, periodic=periodic, reference=self.native_reference, crystal=getattr(self, "periodic_problem", None)) if self._vdw in ("mbd", "mbd-nl") else None

    def _molecular_integrals(self, geometry):
        if (
            self._basis_spec is None and self.integrals is not None and (self._force_grid is not None or self._is_paw_nao)
            and self._geometry is not None and geometry.numbers == self._geometry.numbers
            and geometry.pbc == self._geometry.pbc and geometry.ghosts == self._geometry.ghosts
            and np.array_equal(geometry.cell, self._geometry.cell)
        ):
            old, self.integrals = self.integrals, None
            rebuilt = old.at_geometry(geometry.native())
            del old
            self.context.release_freed_memory()
            return rebuilt
        self.integrals = None
        self.context.release_freed_memory()
        if self._basis_spec is None:
            from .integrations.paw_molecular import build

            return build(self, geometry)
        spec = self._session.molecular_basis_spec(json.dumps(self._basis_spec), self._hubbard_u, self._scf_options, self._periodic_symmetry, self._two_body_fit)
        return self.context.molecular_integrals(
            geometry.native(), basis_spec=spec,
            spacing_bohr=to_bohr(float(self._grid_spacing)), grid=self._grid(geometry),
            kinetic=self._kinetic, cholesky_tolerance=self._cholesky_tolerance, precision=self._precision,
        )

    def _saves_over_its_source(self):
        if self._load_hamiltonian is None or not isinstance(self._save_hamiltonian, (str, os.PathLike)):
            return False
        try:
            return os.path.samefile(self._load_hamiltonian, self._save_hamiltonian)
        except OSError:
            return False

    def _quantum_problem_kwargs(self):
        return {
            "mapping": self._mapping, "sector": self._sector, "symmetry_sector": self._symmetry_sector, "sparse": self._sparse,
            "include_singles": self._include_singles, "pool": self._pool, "precision": self._precision,
            "taper": self._taper, "register_free": self._shots > 0,
        }

    def _build_quantum_problem(self, reference, bloch_momentum):
        common = self._quantum_problem_kwargs()
        if self._supplied_hamiltonian is not None:
            source = self._supplied_hamiltonian
            if isinstance(source, _native.PauliOperator):
                operator = source
            else:
                from .core.mapping import Fermion, PauliSum

                if isinstance(source, Fermion):
                    operator = self.context.fermion_operator(
                        _native.spin_orbital_count(self._hamiltonian_orbitals), self._hamiltonian_particles,
                        [(list(t), float(v.real), float(v.imag)) for t, v in source.terms.items()], mapping=self._mapping,
                    )
                elif isinstance(source, PauliSum):
                    operator = self.context.pauli_operator(source.num_qubits, [(lbl, float(v.real), float(v.imag)) for lbl, v in source.terms.items()])
                else:
                    raise TypeError("hamiltonian must be a Fermion, PauliSum, or native PauliOperator")
            orb, part = self._hamiltonian_orbitals, self._hamiltonian_particles
            mixed = self.context.spin_mixed(operator, orb, part, mapping=self._mapping)
            self.problem = self.context.quantum_problem(operator, orb, part, **spinor_pool.options(self, common, mixed))
        elif self._load_hamiltonian is not None:
            if not os.path.exists(self._load_hamiltonian):
                raise FileNotFoundError(f"load_hamiltonian: no such file: {os.fspath(self._load_hamiltonian)!r}")
            snapshot = self.context.read_snapshot(str(self._load_hamiltonian), "mandacaru-qubit-hamiltonian")
            self._loaded_two_body = _native.snapshot_two_body(snapshot)
            options = spinor_pool.options(self, common, snapshot.spinor)
            self.problem = snapshot.problem(**{k: v for k, v in options.items() if k != "mapping"})
            if self._requested_mapping is not None and self.problem.mapping != self._mapping:
                raise ValueError("mapping disagrees with the cached Hamiltonian")
            self._mapping = self.problem.mapping
        else:
            model = reference.hamiltonian if self._supplied_model is None else self._supplied_model
            measured = {"bloch_momentum": bloch_momentum} if bloch_momentum is not None else {}
            if self._measurement_scheme != "qwc":
                from .integrations import measurement_scheme as scheme_options

                scheme_options.check_model(model, _native)
                measured["measurement"] = self._measurement_scheme
            self.problem = model.problem(**spinor_pool.options(self, common, model.spinor), **measured, whole_pool=self._capabilities.whole_pool)
        if self._hva is not None:
            self.problem = self.problem.hva(**self._hva)
        if reference is None and self._save_hamiltonian and not self._saves_over_its_source():
            from .core.mapping import PauliSum
            from .core.serialization import save_hamiltonian

            save_hamiltonian(
                self._save_hamiltonian,
                PauliSum({l: complex(r, i) for l, r, i in self.problem.hamiltonian_terms}, num_qubits=self.problem.num_qubits),
                mapping=self.problem.mapping, num_particles=self.problem.num_particles,
                n_spatial_orbitals=self.problem.n_spatial_orbitals, spinor=self.problem.spinor, format=self._hamiltonian_format,
            )

    def _quantum_solve_options(self):
        return dict(
            adapt=self.capabilities.solver == "adapt", trotter=self._trotter, quenching=self._quenching,
            tetris=self._tetris, prune=self._prune, optimizer=self._optimizer["method"],
            max_iterations=self._optimizer.get("maxiter", 300), max_evaluations=self._optimizer.get("maxfev", 5000),
            tolerance=self._optimizer.get("tol", 1e-9), track_best=self._optimizer.get("track_best", True),
            max_growth=self._max_growth, gradient_tolerance=self._convergence.get("gradient"),
            energy_tolerance=None if self._convergence.get("energy") is None else _native.energy_to_hartree(float(self._convergence["energy"]), "eV"),
        )

    def _quantum(self, reference, initial_parameters, callback=None, *, bloch_momentum=None):
        from .analysis.states import AnsatzView, SolverView
        from .integrations.transfer import prepare as prepare_transfer, record as record_transfer
        from .optimizers import Optimizer

        self._build_quantum_problem(reference, bloch_momentum)
        opts = dict(self._quantum_solve_options(), initial_parameters=initial_parameters)
        carried = prepare_transfer(self, reference)
        if carried is not None and self._search is None:
            if initial_parameters is not None:
                raise ValueError("choose transferred or explicit initial parameters")
            opts.update(initial_parameters=carried["parameters"], initial_indices=carried["indices"])
            if carried.get("hessian") is not None and opts["optimizer"] in ("SLSQP", "BFGS"):
                opts["initial_hessian"] = carried["hessian"]
        resumed = None if self._resume_path is None else self.context.read_snapshot(str(self._resume_path), "mandacaru-wavefunction-checkpoint")
        executor = None
        if self._execute_circuits:
            if self._search is not None and self.capabilities.objective == "subspace":
                raise NotImplementedError("subspace architecture search requires local state vectors")
            from .integrations.circuits import CircuitExecutor, preflight_run_budget

            executor = CircuitExecutor(self)
            preflight_run_budget(self, opts)
        self._resume_lineage = None if resumed is None else _native.snapshot_lineage(resumed)
        if self._live_quantum_preface:
            from .integrations.reporting import write_quantum_preface

            self._quantum_preface_written = bool(write_quantum_preface(self, reference, self._search_geometry))
        if self._search is None and self.capabilities.objective == "subspace":
            weights = [2.0, 1.0] if self._weights is None else list(self._weights)
            subspace_opts = {k: v for k, v in opts.items() if k not in ("quenching", "tetris", "prune", "initial_indices", "initial_hessian")}
            with self.context.live_progress(*self._live_quantum_args) as live_q:
                with self._stage("parameter optimization"):
                    raw = self.problem.solve_subspace(weights, resume=resumed, executor=executor, **subspace_opts)
            self._live_quantum_emitted = frozenset(live_q.emitted())
            for note in raw.get("notes", ()):
                warnings.warn(note, RuntimeWarning, stacklevel=2)
            if executor is not None:
                raw["execution"], raw["state_kind"], raw["execution_usage"] = self.provider.name, ("none" if self._shots else "statevector"), self.provider.run_usage()
            record_transfer(self, raw)
            self.checkpoint = self.problem.subspace_checkpoint(
                raw["indices"], raw["parameters"].tolist(), adapt=opts["adapt"], product_form=opts["adapt"] or self._trotter,
                weights=weights, energies_ha=raw["energies_ha"], hessian=raw.get("hessian"), hessian_optimizer=self._optimizer["method"],
                status_json=json.dumps({"complete": True, "converged": raw["success"], "termination": raw["message"]}),
            )
            if self._checkpoint_path is not None:
                self.checkpoint.save(str(self._checkpoint_path))
        else:
            def forward(info):
                info = dict(info)
                info["energy"] = _native.to_user_units(float(info["energy_ha"]), "energy", atomic_units=self._atomic_units)
                info["ansatz"] = AnsatzView(self.problem, info["indices"], True)
                callback(info)

            observer = forward if callback is not None and self._search is None else None
            with self.context.live_progress(*self._live_quantum_args) as live_q:
                if self._search is not None:
                    if callback is not None:
                        raise ValueError("growth callbacks apply to ADAPT, not architecture edits")
                    from .integrations.search import run as run_search

                    with self._stage("parameter optimization"):
                        raw = run_search(self, initial_parameters, executor=executor, resume=resumed)
                else:
                    self.run_budget_exhausted = None
                    try:
                        with self._stage("parameter optimization"):
                            raw = self.problem.solve(
                                resume=resumed, callback=observer, executor=executor,
                                checkpoint_path=None if self._checkpoint_every is None else str(self._checkpoint_path),
                                checkpoint_every=self._checkpoint_every or 0, **opts,
                            )
                    except RuntimeError as exc:
                        if executor is not None and executor.stopped is not None:
                            from .backends.measurement import RunBudgetExceeded

                            raise RunBudgetExceeded(executor.stopped) from exc
                        raise
                    for note in raw.get("notes", ()):
                        warnings.warn(note, RuntimeWarning, stacklevel=2)
                    if raw.get("budget_stopped"):
                        self.run_budget_exhausted = raw["message"]
                        warnings.warn(f"the run budget stopped the optimization at its best point so far: {raw['message']}", RuntimeWarning, stacklevel=2)
            self._live_quantum_emitted = frozenset(live_q.emitted())
            if executor is not None:
                raw["execution"], raw["state_kind"], raw["execution_usage"] = self.provider.name, ("none" if self._shots else "statevector"), self.provider.run_usage()
            record_transfer(self, raw)
            status_obj = {"complete": True, "converged": raw["success"], "termination": raw["message"]}
            status = json.dumps({**status_obj, "search_method": self.method, "search_chain": raw["search_chain"]} if "search_chain" in raw else status_obj)
            if self.capabilities.objective == "subspace":
                self.checkpoint = self.problem.subspace_checkpoint(
                    raw["indices"], raw["parameters"].tolist(), adapt=False, product_form=True,
                    weights=[2.0, 1.0] if self._weights is None else list(self._weights), energies_ha=raw["energies_ha"],
                    hessian=raw.get("hessian"), hessian_optimizer=self._optimizer["method"], status_json=status,
                )
            else:
                self.checkpoint = self.problem.checkpoint(
                    raw["indices"], raw["parameters"].tolist(), product_form=opts["adapt"] or self._trotter,
                    energy_ha=raw["energy_ha"], method=self._session.checkpoint_method_name(),
                    hessian=raw.get("hessian"), hessian_optimizer=self._optimizer["method"], status_json=status,
                )
            if self._checkpoint_path is not None:
                self.checkpoint.save(str(self._checkpoint_path))
        raw["embedding"] = self._embedded
        self.solver = SolverView(self.problem, raw, self.checkpoint, opts["adapt"] or self._trotter)
        self.solver.optimizer = Optimizer(method=self._optimizer["method"], maxiter=self._optimizer.get("maxiter", 300), tol=self._optimizer.get("tol", 1e-9))
        result = CalculationResult(
            method=self.method, context=self.context, solver=self.solver, profile=self._profile, problem=self.problem,
            reference=None if reference is None else reference.scf, integrals=None if reference is None else self.integrals,
            active_space=self._active_spec, two_body=(self._two_body_representation, self._two_body_truncation_ha),
            model=None if reference is None else reference.hamiltonian, raw=raw, mapping=self._mapping, atomic_units=self._atomic_units,
        )
        result._device = weakref.ref(self)
        if self._supplied_model is not None and self._search_geometry is not None and any(self._search_geometry.pbc):
            result._nao_model = self._supplied_model
            result._nao_geometry = self._search_geometry
        if resumed is not None:
            self._resume_path = None
        if result.optimizer_failures:
            warnings.warn(
                f"the inner optimizer did not converge in {len(result.optimizer_failures)} inner minimizations; "
                f"last message: {result.optimizer_failures[-1][1]!r}; outer convergence: {result.success} ({raw['message']})",
                RuntimeWarning, stacklevel=2,
            )
        return result

    def _periodic(self, geometry):
        if self._two_body_fit is not None and not nao_crystal.is_route(self, geometry):
            raise ValueError('two_body methods "ri-v" and "ri-lvl" are for molecules and NAO crystals; this periodic system has no density fit')
        if self._plane_waves is not None or nao_crystal.is_route(self, geometry):
            return (plane_waves if self._plane_waves is not None else nao_crystal).solve(self, geometry)
        self._session.validate_periodic_entry("excited_state" in self._scf_options, self.xc)
        if self._load_crystal is not None:
            self.periodic_problem = self.context.load_crystal(str(self._load_crystal))
            self._session.validate_periodic_post_load(
                requested_xc=self._requested_xc, xc=self.xc, precision=self._precision,
                loaded_crystal_path=str(self._load_crystal), loaded_precision=self.periodic_problem.precision,
                crystal_functional=self.periodic_problem.functional, exxdiv_treatment=self._periodic_options["exxdiv_treatment"],
            )
            hubbard.check_loaded(self._hubbard_u, self.periodic_problem)
        else:
            from .integrations.ase import atoms_from_geometry
            from .integrations.paw import configure

            if self.method == "dft" and geometry is not None and any(geometry.magnetic_moments):
                self._unrestricted = True
            configure(self, atoms_from_geometry(geometry))
            self._session.validate_periodic_post_load(
                requested_xc=None if self.method in ("rhf", "uhf", "ghf") else self._requested_xc, xc=self.xc, precision=self._precision,
                loaded_crystal_path=None, loaded_precision=None,
                crystal_functional=self.periodic_problem.functional, exxdiv_treatment=self._periodic_options["exxdiv_treatment"],
            )
        self._xc = self.periodic_problem.functional
        if self._save_crystal:
            self.periodic_problem.save(str(self._save_crystal))
        self.context.release_freed_memory()
        states = {"save_state": None if self._save_state is None else str(self._save_state),
                  "load_state": None if self._load_state is None else str(self._load_state)}
        with self._stage("self-consistent field (SCF)"):
            periodic = self.periodic_problem.solve(**self._periodic_options, **self._scf_checkpoint, **states)
        return CalculationResult(
            method=self.method, context=self.context, raw=periodic.snapshot(include_matrices=False),
            periodic=periodic, crystal=self.periodic_problem, atomic_units=self._atomic_units, dispersion=self._dispersion(geometry, periodic=periodic),
        )

    def _periodic_quantum(self, geometry, initial_parameters, callback=None):
        from .integrations.bloch import check_geometry, kspace_model, paw_supercell_integrals, supercell_options
        from .structure import Geometry
        from .units import to_angstrom

        size = check_geometry(self, geometry)
        native = geometry.native()
        numbers, positions, cell, moments = _native.repeat_cell(
            [int(z) for z in native.numbers], to_angstrom(native.positions_bohr),
            to_angstrom(native.cell_bohr), [float(m) for m in geometry.magnetic_moments], list(size),
        )
        supercell_geom = Geometry(tuple(numbers), positions, cell, tuple(native.pbc), magnetic_moments=moments)
        with self._stage("integration: periodic supercell integrals"):
            self.integrals = paw_supercell_integrals(self, geometry, size) if self._basis_spec is None else _native.supercell_integrals(
                self.context, geometry.native(), list(size), **supercell_options(self),
            )
        self.n_supercells = int(_native.bloch_supercell(self.integrals)["n_cells"])
        particles = self.integrals.particles(charge=self._charge, n_electrons=self._n_electrons, magnetic_moments=[float(m) for m in supercell_geom.magnetic_moments])
        reference = self._mean_field(supercell_geom, particles)
        result = self._quantum(reference, initial_parameters, callback, bloch_momentum=kspace_model(self, reference))
        self._bloch_reference = reference
        self._finite_size = ("supercell", self.native_reference)
        self.solver.mapping = self._mapping
        result._periodic_geometry, result._calculator = geometry, self
        return result

    def _has_spin_orbit_dataset(self, value):
        from ase.data import chemical_symbols

        if isinstance(self._basis_spec, dict) and self._basis_spec.get("name") == "NAO":
            return bool(self._basis_spec.get("spin_orbit"))  # the ZORA spin-orbit term of a relativity="scalar" basis

        dataset = getattr(self, "_paw_dataset", None)
        if dataset is None and isinstance(self._basis, dict):
            dataset = self._basis.get("paw_dataset")
        if dataset is None and isinstance(self._basis_spec, dict):
            dataset = self._basis_spec.get("paw_dataset")
        if dataset is None:
            return False
        from .pseudopotentials import get_paw

        return any(getattr(get_paw(chemical_symbols[z], dataset, xc="hf" if self.method in ("rhf", "uhf", "ghf") else self.xc), "has_spin_orbit", False) for z in value.numbers)

    def run(self, geometry=None, *, initial_parameters=None, callback=None, log_expressivity=False):
        """Run the calculation and return its ``CalculationResult``."""
        with self.resources.lock:
            if self.resources.closed:
                raise RuntimeError("calculator is closed")
            source = geometry if geometry is not None else self._attached_atoms
            value = geometry_value(source) if source is not None else self._geometry
            self._charge = int(_native.Session.resolve_charge(
                float(self._requested_charge),
                0.0 if value is None else float(value.total_initial_charge),
            ))
            self._search_geometry = value
            xfer.capture(self)
            self.result = self.solver = self.checkpoint = self.native_reference = self.problem = self._resume_lineage = None
            self._supplied_model, self._embedded, self._nao_bloch, self._finite_size = self._user_supplied_model, None, None, None
            self.__dict__.pop("_bloch_reference", None)
            self.__dict__.pop("_held", None)
            if self._basis_spec is not None:
                self.integrals = None
            self._drop_crystal()
            self._unrestricted = self._requested_unrestricted or (
                self.method == "dft" and value is not None and any(value.pbc) and any(value.magnetic_moments)
            )
            self.results, self.n_supercells = {}, 1
            is_periodic = plane_waves.require_cell(self, value) or (value is not None and any(value.pbc))
            route = nao_crystal.route(self, value, self._session.validate_run(
                log_expressivity=log_expressivity, shots=float(self._shots),
                symmetry_sector=self._symmetry_sector, has_geometry=value is not None, is_periodic=is_periodic,
                has_load_crystal=self._load_crystal is not None,
                has_supplied_quantum=any(x is not None for x in (self._load_hamiltonian, self._supplied_model, self._supplied_hamiltonian)),
                crystal_orbitals=self._crystal_orbitals, kpts_workers=self.context.kpts, bands_workers=self.context.bands,
                exxdiv_treatment=self._periodic_options["exxdiv_treatment"], xc=self._xc,
            ))
            if (self._save_state or self._load_state) and route != "periodic_dft":
                raise ValueError("save_state and load_state keep the converged state of a crystal's SCF: this run is not one")
            self._require_embedding_route(route)
            from .utils.logging import live_targets
            from .integrations.reporting import write_calculation, write_step_header

            # Single live-written log stream: open the step header once, append live solver
            # blocks/rows as each iteration completes, and append the closing summary on finish.
            header_written = bool(self.trace or self.txt is not None)
            if header_written:
                write_step_header(self, value)
            live_args = (*live_targets(self.txt, self.trace, append=header_written or None), "Ha" if self._atomic_units else "eV")
            quantum_route = route in ("molecular_quantum", "periodic_quantum", "supplied_quantum")
            self._live_quantum_preface = header_written and quantum_route
            self._live_quantum_args = (None, False, None, live_args[-1]) if log_expressivity else live_args
            self._quantum_preface_written = False
            self._live_quantum_emitted = frozenset()
            if quantum_route:
                if route == "periodic_quantum":
                    result = self._periodic_quantum(value, initial_parameters, callback)
                elif route == "supplied_quantum":
                    result = self._quantum(None, initial_parameters, callback)
                else:
                    hubbard.require_crystal(self._hubbard_u, value.pbc, method=self._method)
                    reference = self._mean_field(value)
                    if not reference.success:
                        raise RuntimeError("native SCF did not converge")
                    if self._save_hamiltonian:
                        reference.save_hamiltonian(self._save_hamiltonian, format=self._hamiltonian_format)
                    result = self._quantum_over_candidates(reference, initial_parameters, callback)
                live_emitted = self._live_quantum_emitted
                scf_times = ()
            else:
                with self.context.live_progress(*live_args) as live:
                    if route == "periodic_dft":
                        result = self._periodic(value)
                    else:
                        hubbard.require_crystal(self._hubbard_u, value.pbc, method=self._method)
                        reference = self._mean_field(value)
                        if not reference.success:
                            raise RuntimeError("native SCF did not converge")
                        if self._save_hamiltonian:
                            reference.save_hamiltonian(self._save_hamiltonian, format=self._hamiltonian_format)
                        result = reference
                live_emitted = frozenset(live.emitted())
                scf_times = live.scf_clock_times()
            self._geometry = value
            if isinstance(source, Atoms):
                self.atoms = source.copy()
            self.result = hubbard.warn_shells(result)
            cells = self.n_supercells if (self.capabilities.quantum and is_periodic) else 1
            periodic_magmom = result._raw["magnetic_moment"] if (self.method in ("dft", "uhf", "ghf") and (result.periodic is not None or self._plane_waves is not None or nao_crystal.is_route(self, value))) else None
            particles = tuple(self.native_reference.num_particles) if (self.method in ("dft", "uhf", "ghf") and self.native_reference is not None and result.periodic is None and self._plane_waves is None and not nao_crystal.is_route(self, value)) else None
            self.results = self._session.run_results(float(result.energy_hartree), float(result.free_energy_hartree),
                                                     cells=cells, periodic_magmom=periodic_magmom, particles=particles)
            if self._charge_analysis:
                methods = [self._charge_analysis] if isinstance(self._charge_analysis, str) else list(self._charge_analysis)
                self.results["partial_charges"] = {m: self.result.partial_charges(method=m) for m in methods}
            if header_written:
                write_calculation(
                    self, result, value, log_expressivity=log_expressivity,
                    live_emitted=live_emitted, header_written=header_written,
                    scf_clock_times=scf_times, preface_written=self._quantum_preface_written,
                )
            return result

    def energy_levels(self, num_states=2, *, restarts=4, beta=None, seed=0):
        """Sequential variational deflation with native overlap penalties."""
        if self.method != "vqe":
            raise ValueError("sequential deflation requires a fixed VQE ansatz")
        if self.result is None:
            self.run()
        from .analysis.excitations import EnergyLevels

        raw = self.problem.energy_levels(
            num_states=num_states, restarts=restarts, beta=beta, seed=seed, trotter=self._trotter,
            optimizer=self._optimizer["method"], max_iterations=self._optimizer.get("maxiter", 300),
            max_evaluations=self._optimizer.get("maxfev", 5000), tolerance=self._optimizer.get("tol", 1e-9),
        )
        return EnergyLevels(
            energies=_native.to_user_units(np.ascontiguousarray(raw["energies_ha"], dtype=float), "energy", atomic_units=self._atomic_units),
            states=self.problem.expand_state(raw["states"]),
            reference_energy=_native.to_user_units(float(raw["reference_ha"]), "energy", atomic_units=self._atomic_units),
            num_evaluations=raw["num_evaluations"], success=tuple(raw["success"]), messages=tuple(raw["messages"]),
            energy_unit="Ha" if self._atomic_units else "eV",
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=None):
        with self.resources.lock:
            if self.resources.closed:
                raise RuntimeError("calculator is closed")
            started, self._stages, self._native_marks = time.perf_counter(), {}, self.context.stage_seconds()
            source = atoms if atoms is not None else (self._attached_atoms if self._attached_atoms is not None else self._geometry)
            geometry = None if source is None else geometry_value(source)
            if isinstance(source, Atoms):
                Calculator.calculate(self, source, properties, system_changes)
            periodic_geometry = geometry is not None and any(geometry.pbc)
            plane_waves.refuse_properties(self, properties)
            charged_in_field = (
                self._electric_field_options.get("electric_field") is not None
                and bool(self._charge)
            )
            plan = self._session.validate_calculate(
                list(properties), is_periodic=periodic_geometry, precision=self._precision,
                kinetic=self._kinetic,
                project_translation_false=(self._project_translation is False) or charged_in_field,
                n_atoms=0 if geometry is None else len(geometry.numbers), is_paw_basis=self._basis_spec is None, xc=self.xc,
            )
            if plan["stress_nonperiodic"]:
                raise PropertyNotImplementedError("stress is only available for periodic structures")
            if periodic_geometry and self.capabilities.quantum:
                from .integrations.bloch import check_derivatives

                check_derivatives(self, properties)
            reusable = (
                self.result is not None and "energy" in self.results
                and (geometry is None if self._geometry is None else geometry.same_as(self._geometry))
            )
            if not reusable:
                if self._force_grid is not None and geometry is not None and self._geometry is not None and (geometry.numbers != self._geometry.numbers or geometry.pbc != self._geometry.pbc or geometry.ghosts != self._geometry.ghosts or not np.array_equal(geometry.cell, self._geometry.cell)):
                    self._force_grid = None
                self.solver = self.problem = self.native_reference = None
                if not self._transfer: self.result = None
                if self._basis_spec is not None: self.integrals = None
                self.results.clear(); self._drop_crystal()
            # Forces on a uniform-grid basis stay on one grid across geometries. The points of
            # NAO move with its atoms: no uniform grid is built for it.
            if plan["need_force_grid"] and self._force_grid is None and not self._is_paw_nao and (
                self._basis_spec is None or self._basis_spec.get("name") != "NAO"
            ):
                self._force_grid = (
                    self.integrals.grid if (reusable and self.integrals is not None) else self._grid(geometry)
                ) or _native.SpatialGrid.from_geometry(geometry.native(), [to_bohr(float(self._grid_spacing))] * 3)
            result = self.result if reusable else self.run(geometry)
            did_compute = not reusable
            # Where a NAO or plane-wave result keeps the derivatives it already holds (empty for the others).
            held = result._raw.get("plane_wave_basis", result._raw) if isinstance(result, (nao_crystal.NaoCrystalResult, plane_waves.PlaneWaveResult)) else {}
            if plan["want_forces"]:
                from .integrations.reporting import write_forces

                if result.periodic is not None:
                    with self._stage("nuclear gradient (forces)"):
                        self.results["forces"] = result.forces()
                    did_compute = True
                    if "stress" not in self.results and (plan["want_stress"] or self._session.requested_derivatives().get("stress")):
                        try:
                            with self._stage("stress tensor"):
                                self.results["stress"] = result.stress()
                        except (NotImplementedError, ValueError):
                            self.results.pop("stress", None)
                    write_forces(self, result, geometry, internal=False, translated=False)
                elif periodic_geometry and self.capabilities.quantum and self._basis_spec is not None:
                    from .integrations.bloch import supercell_forces

                    had_cached = getattr(result, "_crystal_forces", None) is not None
                    if had_cached:
                        self.results["forces"] = supercell_forces(self, geometry, result)
                    else:
                        with self._stage("nuclear gradient (forces)"):
                            self.results["forces"] = supercell_forces(self, geometry, result)
                        did_compute = True
                    if "stress" not in self.results and hasattr(result, "_crystal_stress"):
                        self.results["stress"] = result.stress()
                    write_forces(self, result, geometry, internal=False, translated=False)
                else:
                    if reusable and self._basis_report:
                        from .pseudopotentials.diffuse import warn_if_cut

                        warn_if_cut(self._basis_report.get("diffuse_box"))
                    if "forces_hartree_bohr" in held:
                        self.results["forces"] = result.forces(internal=plan["internal_forces"], project_translation=plan["project_translation"])
                    else:
                        with self._stage("nuclear gradient (forces)"):
                            self.results["forces"] = result.forces(internal=plan["internal_forces"], project_translation=plan["project_translation"])
                        did_compute = True
                    if "stress" not in self.results and isinstance(result, nao_crystal.NaoCrystalResult) and "stress_hartree_bohr3" in held:
                        self.results["stress"] = result.stress()
                    write_forces(self, result, geometry, internal=plan["internal_forces"], translated=plan["project_translation"])
                self._arm_exit_hook()
            if plan["want_stress"] and "stress" not in self.results:
                if hasattr(result, "_crystal_stress") or "stress_hartree_bohr3" in held:
                    self.results["stress"] = result.stress()
                else:
                    with self._stage("stress tensor"):
                        self.results["stress"] = result.stress()
                    did_compute = True
                if not plan["want_forces"]:
                    from .integrations.reporting import write_stress

                    write_stress(self, self.results["stress"])
            if "charges" in properties and "charges" not in self.results: self.results["charges"] = np.asarray(result.partial_charges(getattr(result, "default_charge_method", "bader"))["charges"], dtype=float)
            if "magmoms" in properties and "magmoms" not in self.results: self.results["magmoms"] = np.asarray(result.magnetic_moments(), dtype=float)
            if did_compute and (self.trace or self.txt is not None):
                from .integrations.reporting import write_performance

                write_performance(self, result, time.perf_counter() - started, solver_ran=not reusable)
            self.context.release_freed_memory()
            return result

    def _arm_exit_hook(self):
        if not self._exit_hook_armed and (self.trace or self.txt is not None):
            self._exit_hook_armed = True
            atexit.register(_close_log_at_exit, weakref.ref(self))

    def _write_summary_at_exit(self):
        try:
            steps = len(getattr(self, "_optimization_history", ()))
            self.write_optimization_summary(status=(
                f"completion not signaled: the process exited after {steps} geometry "
                "step(s), which does not establish that the optimization finished or "
                "converged (call write_optimization_summary(optimizer=...) to record the verdict)"
            ))
        except Exception:
            pass

    def write_optimization_summary(self, atoms=None, fmax=None, optimizer=None, force=False, status=None):
        """Record the geometry history and ASE optimizer's completion verdict."""
        from .integrations.reporting import write_optimization_summary

        with self.resources.lock:
            return write_optimization_summary(self, atoms, fmax, optimizer, force, status)

    def set_atoms(self, atoms): self._attached_atoms = atoms

    _attached_atoms = WeakAttachedAtoms()

    def get_property(self, name, atoms=None, allow_calculation=True):
        with self.resources.lock:
            if self.resources.closed:
                raise RuntimeError("calculator is closed")
            if name not in self.implemented_properties:
                raise PropertyNotImplementedError(f"{name} is not implemented for {self.method}")
            target = atoms if atoms is not None else self._attached_atoms
            geometry = None if target is None else geometry_value(target)
            same_geom = geometry is None or geometry.same_as(self._geometry)
            if not same_geom or name not in self.results:
                if not allow_calculation:
                    return None
                self.calculate(target, properties=(name,))
            value = self.results[name]
            return np.array(value, copy=True) if isinstance(value, np.ndarray) else value

    def get_potential_energy(self, atoms=None, force_consistent=False):
        return self.get_property("free_energy" if force_consistent else "energy", atoms)

    def measured_rdms(self):
        """Return spin-summed spatial 1- and 2-RDMs measured on the configured circuit device."""
        from .integrations.circuits import measure_rdms

        return measure_rdms(self)

    def get_forces(self, atoms=None): return self.get_property("forces", atoms)

    def get_stress(self, atoms=None, voigt=True):
        val = filter_cap.stress_checked(self, self.get_property("stress", atoms))
        if not voigt and hasattr(val, "shape") and val.shape == (6,):
            from ase.stress import voigt_6_to_full_3x3_stress

            return voigt_6_to_full_3x3_stress(val)
        return val

    def hubbard_response(
        self, alphas=(0.05, 0.1), *, self_consistent=False, damping=0.5,
        max_iterations=10, tolerance=None, kernel="spin-summed", spread_tolerance=None,
    ):
        """Calculate linear-response Hubbard U parameters on a converged crystal or molecule."""
        with plane_waves.refuse_analysis(self).resources.lock:
            if self.resources.closed:
                raise RuntimeError("calculator is closed")
            if self.result is None or "energy" not in self.results:
                if self._attached_atoms is None:
                    raise RuntimeError("calculator has no attached atoms and no prior calculation")
                self.calculate(self._attached_atoms, properties=("energy",))
            unit, energy_scale, alphas_ha, tol_ha, spread_ha = _native.Session.hubbard_response_units(
                [float(a) for a in alphas],
                tolerance=None if tolerance is None else float(tolerance),
                spread_tolerance=None if spread_tolerance is None else float(spread_tolerance),
                atomic_units=self._atomic_units,
            )
            if isinstance(self.result, nao_crystal.NaoCrystalResult):
                resp = nao_crystal.hubbard_response(self, self.result, alphas_ha[0], energy_scale, unit, self_consistent)
            elif self.result.periodic is not None:
                resp = self.result.periodic.hubbard_response(
                    alphas=alphas_ha, self_consistent=bool(self_consistent), damping=float(damping),
                    max_iterations=int(max_iterations), tolerance_ha=tol_ha, kernel=kernel,
                    spread_tolerance_ha=spread_ha, energy_scale=energy_scale, unit=unit,
                )
            elif self.native_reference is not None and self.method == "dft":
                if self_consistent:
                    raise NotImplementedError("self_consistent hubbard_response is only implemented for crystals")
                resp = self.native_reference.hubbard_response(self._xc, alphas=alphas_ha, energy_scale=energy_scale, unit=unit)
            else:
                raise ValueError("hubbard_response requires a converged DFT crystal or molecular PAW-LCAO or NAO calculation")
            from .integrations import reporting

            reporting.write_hubbard_response(self, resp)
            return resp

    def reset(self):
        with self.resources.lock:
            self.atoms = self.result = self._geometry = self.integrals = self.native_reference = self.problem = self.solver = self._force_grid = None
            self._supplied_model, self._embedded, self._nao_bloch, self._finite_size = self._user_supplied_model, None, None, None
            self._unrestricted = self._requested_unrestricted
            self._last_nao_state = self._last_force_geometry = self._transfer_seed = None
            self.__dict__.pop("_bloch_reference", None)
            self.__dict__.pop("_held", None)
            self.results = {}
            self._drop_crystal()

    def _drop_crystal(self):
        self.__dict__.pop("periodic_problem", None)
        if hasattr(self, "context") and self.context is not None:
            self.context.release_freed_memory()

    def close(self):
        with self.resources.lock:
            if getattr(self, "_optimization_history", None) and not getattr(self, "_summary_written", False):
                self._write_summary_at_exit()
            self.reset()
            hist = self.__dict__.pop("_optimization_history", None)
            if hasattr(hist, "close"):
                hist.close()
            self._attached_atoms = None
            self.resources.close()

    def __getstate__(self):
        return {"options": copy.deepcopy(self._constructor_options)}

    def __setstate__(self, state):
        self.__init__(**state["options"])

    def __deepcopy__(self, memo):
        clone = type(self)(**copy.deepcopy(self._constructor_options, memo))
        memo[id(self)] = clone
        return clone

    def __enter__(self): return self
    def __exit__(self, *args): self.close()
