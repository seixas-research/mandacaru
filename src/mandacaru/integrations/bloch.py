"""The calculator side of the quantum methods on a crystal: option checks and native views.

``vqe``, ``adapt-vqe``, ``vasqa``, ``valsqa``, ``subspace-vasqa`` and ``subspace-valsqa`` (the
methods marked periodic in ``mandacaru-engine/src/methods.rs``; ``subspace-vqe`` and
``subspace-adapt-vqe`` are not) on a structure with a periodic axis solve the
Born-von Karman supercell of a Gamma-centered ``kpts`` mesh (Gamma alone by default), on the
hydrogen-like or Gaussian basis (``molecular::periodic``) or on PAW-LCAO, built from the crystal
setup (``molecular::periodic::paw``); the Hamiltonian, the unfolded mean-field bands, the spectral
function and the tetrahedron density of states are computed in Rust (``molecular::spectral``,
``periodic::tetrahedron``). This module validates options, hands arrays across and wraps the
results; it computes nothing.
"""

from __future__ import annotations

import json
import warnings

import numpy as np

from .. import _native


def _check_supercell_options(calculation):
    if calculation._explicit_grid is not None:
        raise ValueError("the periodic supercell builds its own grid, commensurate with the primitive cell: set grid_spacing instead of grid")
    if calculation._kinetic != "spectral":
        raise ValueError("the periodic supercell Hamiltonian uses the spectral kinetic operator, which is periodic on the cell: use kinetic='spectral'")
    if calculation._precision != "float64":
        raise ValueError("the periodic supercell Hamiltonian is built in float64 only: use precision='float64'")


def check_geometry(calculation, geometry):
    """Run-time checks of a quantum method on a periodic geometry; returns the mesh size."""
    if not calculation.capabilities.periodic:
        raise ValueError(f"method={calculation.method!r} has no periodic form: use vqe, adapt-vqe, vasqa, valsqa, subspace-vasqa or subspace-valsqa for a crystal")
    _check_supercell_options(calculation)
    if geometry.moment_vectors is not None and geometry.moment_vectors.any():
        raise NotImplementedError("noncollinear initial moments (one vector per atom) start the spinor crystal of method='dft' only: the supercell of a quantum method takes its electron counts from one moment per atom and its reference has no directed start; pass numbers or no moments")
    return tuple(_native.Session.supercell_mesh(calculation._kpts_spec, [bool(p) for p in geometry.pbc]))


def kspace_model(calculation, reference):
    """Build the crystal-momentum Bloch model for ``crystal_orbitals='k-space'``, or return ``None``."""
    if calculation._crystal_orbitals != "k-space" or calculation._supplied_model is not None or calculation._load_hamiltonian is not None:
        return None
    spec = None if calculation._active_spec is None else json.dumps(calculation._active_spec)
    with calculation._stage("Bloch k-space orbital transformation"):
        reference._model, mesh, orbital_k = calculation.native_reference.bloch_model(spec, representation=calculation._two_body_representation, truncation=calculation._two_body_truncation_ha)
    return mesh, orbital_k


def paw_supercell_integrals(calculation, geometry, size):
    """The PAW-LCAO supercell Hamiltonian of the Gamma-centered mesh ``size``.

    The crystal setup request is the one ``method='dft'`` builds (``setup_block.setup_request``);
    the binding sets the crystal up at Gamma and the supercell forms its mesh itself
    (``molecular::periodic::paw``). The datasets follow the molecular rule, ``lda-sr`` unless
    ``paw_dataset`` names another set; a spin-orbit set is built as a spinor setup, whose supercell
    folds the crystal's spin-orbit term and is solved by generalized Hartree-Fock. UPAW-LCAO is
    refused until it is gated.
    """
    from ..models.setup import pseudopotential_family, resolve_basis
    from ..pseudopotentials.environment import with_functional_set
    from .ase import atoms_from_geometry
    from .setup_block import setup_request, spin_orbit_symbols

    atoms, (name, options) = atoms_from_geometry(geometry), resolve_basis(calculation._basis)
    family = pseudopotential_family(name)
    if family.name != "paw-lcao":
        raise NotImplementedError(f"a {family.name.upper()} basis is not available for the periodic quantum methods yet: use basis='PAW-LCAO' or 'HAO'")
    options = with_functional_set(family.name, options, calculation.xc)
    spinor = bool(spin_orbit_symbols(atoms, options, family.name))
    request, paths = setup_request(calculation, atoms, family, options, np.zeros(len(atoms)), spinor)
    # The engine's default is the calculator's (1e-8 eV); only a requested tolerance is passed.
    tolerance = calculation._cholesky_tolerance if calculation._two_body_requested else None
    return _native.paw_supercell_integrals(calculation.context, json.dumps(request), paths, list(size), cholesky_tolerance=tolerance)


def hao_supercell_options(calculation):
    """The supercell Hamiltonian's options on the hydrogen-like (HAO) basis."""
    return dict(basis_spec=json.dumps(calculation._basis_spec), precision=calculation._precision,
                spacing_bohr=_native.length_to_bohr(float(calculation._grid_spacing), "angstrom"),
                cholesky_tolerance=calculation._cholesky_tolerance)


def hao_forces(calculation, geometry, result):
    """The crystal force (eV/A) of a quantum method on the HAO supercell (owner Q2): the engine
    reruns the calculation at the 6N displaced geometries from one request
    (``session::periodic_quantum``) and takes the central difference of the energies per cell;
    this hands it the options of each stage.

    An active space that splits an exactly degenerate orbital group is refused before any
    displaced run: no deterministic frame covers a periodic grid, so every displaced calculation
    keeps whichever members its eigensolver returned, and the differences are not a derivative
    (LiH chain, 3 k-points, 4 orbitals cutting a +-k pair, 2026-11-12: net force 0.016 eV/A,
    components changing with the step, nonzero forces across a mirror plane).
    """
    result._reference.require_unsplit(result.hamiltonian, "the crystal force of a quantum method")
    active = calculation._active_spec
    raw = _native.periodic_quantum_finite_difference_forces(
        calculation.context, geometry.native(), [float(m) for m in geometry.magnetic_moments],
        _native.Session.supercell_mesh(calculation._kpts_spec, [bool(p) for p in geometry.pbc]),
        method=calculation.method, **hao_supercell_options(calculation), charge=calculation._charge,
        n_electrons=calculation._n_electrons, crystal_orbitals=calculation._crystal_orbitals,
        active_space=None if active is None else json.dumps(active),
        representation=calculation._two_body_representation, truncation=calculation._two_body_truncation_ha,
        scf_options=calculation._scf_options, problem_options=calculation._quantum_problem_kwargs(),
        hva=calculation._hva, solve_options=calculation._quantum_solve_options())
    for note in raw["warnings"]:
        warnings.warn(note, RuntimeWarning, stacklevel=3)
    result.force_details = {"scheme": raw["scheme"], "step_bohr": raw["step_bohr"]}
    return _native.to_user_units(np.ascontiguousarray(raw["forces_ha_per_bohr"], dtype=float), "force")


def check_derivatives(calculation, properties):
    """Which derivatives of a quantum method on a crystal exist, refused before any work.

    On a PAW-LCAO supercell the forces are analytic (Bloch-VQE stage 6a, the Rust gradient of the
    energy per cell). On the HAO basis they are central finite differences of the supercell energy
    per cell (owner Q2 keeps that route), run by the engine from one request
    (``session::periodic_quantum``); an architecture search is refused there, since its displaced
    runs would be separate searches. The HAO energy is exactly
    invariant under a rigid translation of the crystal (band-limited orbitals and a G-space ion
    potential, ``molecular::periodic``: 1e-12 eV per cell), so the forces sum to zero, and a
    displacement only changes phases, so the energy is smooth in the positions. The error of the
    force is the grid convergence of the band-limited basis (H2 chain, bond derivative: -5.155,
    -5.033, -5.321, -5.153, -5.036, -5.056 eV/A at grid_spacing 0.25, 0.2, 0.15, 0.125, 0.1,
    0.075), not the step (-5.03257, -5.03272, -5.03333 eV/A at 1, 2, 4 mA). Stress on a PAW-LCAO
    supercell is analytic (Bloch-VQE stage 6d, the Rust strain derivative of the energy per cell).
    Stress on an HAO or Gaussian basis is refused: a strain moves the grid's wavevectors against
    the band limit, and the set of plane waves kept changes discontinuously (jumps of 6 to 30 meV
    per cell in the second difference of E under a 1 percent uniaxial strain, H2 chain at
    grid_spacing 0.2 and 0.25, 2026-11-10).
    """
    if "stress" in properties and calculation._basis_spec is not None:
        raise NotImplementedError(
            "no stress for a quantum method on a crystal: a strain changes the set of plane "
            "waves inside the band limit of the supercell orbitals, so a finite difference of "
            "the energy jumps; use method='dft' or a PAW-LCAO basis for stress")
    if "forces" in properties and calculation._basis_spec is not None:
        if calculation._execute_circuits:
            raise NotImplementedError(
                "crystal forces on an HAO or Gaussian basis need the state vector (they difference "
                "its energies); a circuit run (shots, a device, execute_circuits) has none")
        supplied = (("hamiltonian", calculation._supplied_hamiltonian), ("native_model", calculation._supplied_model), ("load_hamiltonian", calculation._load_hamiltonian))
        calculation._session.refuse_finite_difference_forces([n for n, v in supplied if v is not None])
    elif ("forces" in properties or "stress" in properties) and calculation._basis_spec is None and calculation._execute_circuits and calculation._crystal_orbitals == "k-space":
        raise NotImplementedError("measured device derivatives on a PAW-LCAO supercell use real supercell orbitals "
                                  "rather than complex Bloch orbitals: pass crystal_orbitals='real-space'")


def supercell(calculation):
    """The native description of the last supercell (mesh, k-points, orbital map)."""
    integrals = getattr(calculation, "integrals", None)
    if integrals is None or calculation.result is None:
        raise RuntimeError("run a quantum calculation on a crystal first")
    try:
        return _native.bloch_supercell(integrals)
    except ValueError:
        raise RuntimeError(
            "the last calculation was not a periodic supercell: k-resolved views need a "
            "quantum method on a crystal"
        ) from None


def is_supercell(calculation):
    try:
        return calculation.native_reference is not None and bool(supercell(calculation))
    except (AttributeError, RuntimeError):
        return False


def bands_at(calculation, fractional):
    """Unfolded mean-field eigenvalues (Hartree) and Lowdin weights at fractional k-points."""
    supercell(calculation)
    raw = _native.bloch_bands(calculation.native_reference,
                              [list(map(float, k)) for k in fractional])
    return np.asarray(raw["eigenvalues"]), np.asarray(raw["weights"])


def _extract_bloch_state(calculation, *, krylov=200, root=0):
    """Validate and return ``(cell, problem, reference, state)`` for a correlated Bloch view."""
    if type(krylov) is not int or krylov < 1 or type(root) is not int:
        raise ValueError("krylov must be a positive integer and root an integer")
    cell = supercell(calculation)
    if calculation._shots:
        raise NotImplementedError("the spectral function is computed from the state vector; a shot-based run has none")
    raw = calculation.result._raw if calculation.result is not None else {}
    raw_state = raw["states"][root] if "states" in raw and root in range(len(raw["states"])) else (None if root else raw.get("state"))
    reference = getattr(calculation, "_bloch_reference", None)
    if calculation.problem is None or raw_state is None or reference is None:
        raise ValueError("invalid excited root, missing variational eigenstate, or missing Bloch reference")
    return cell, calculation.problem, reference, np.ascontiguousarray(raw_state, dtype=np.complex128)


def correlated_bands_at(calculation, fractional, *, krylov=200, root=0):
    """Correlated quasiparticle bands (Hartree) and chemical potential (Hartree) at fractional k-points."""
    _cell, problem, reference, state = _extract_bloch_state(calculation, krylov=krylov, root=root)
    raw = _native.bloch_correlated_bands(
        calculation.native_reference, reference.hamiltonian, problem,
        state, [list(map(float, k)) for k in fractional], krylov=krylov)
    return np.asarray(raw["eigenvalues"]), float(raw["chemical_potential_ha"])


def spectral_function(calculation, *, energies=None, eta=0.1, kpoints=None, krylov=200,
                      path=None, irreducible=False, root=0):
    """The Lehmann spectral function of the correlated supercell state at mesh k-points,
    or along a band path (``path``): the mesh points on it, in path order."""
    from ..analysis.bloch import SpectralFunction
    from ..analysis.kspace import KPath
    from . import kspace

    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive and finite (eV)")
    if path is not None and kpoints is not None:
        raise ValueError("give either kpoints or a band path, not both")
    if irreducible and path is None:
        raise ValueError("irreducible=True reduces the points of a band path: pass path=, e.g. path='GXMG'")
    cell, problem, reference, state = _extract_bloch_state(calculation, krylov=krylov, root=root)
    eta_ha = _native.energy_to_hartree(float(eta), "eV")
    axis_ha = None if energies is None else _native.energy_to_hartree(np.ascontiguousarray(energies, dtype=float), "eV")
    if path is None:
        points = np.asarray(cell["kpoints"] if kpoints is None else kpoints, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("kpoints must be a sequence of fractional (k1, k2, k3)")
        raw = _native.bloch_spectral_function(calculation.native_reference, reference.hamiltonian, problem, state, [list(map(float, k)) for k in points], eta_ha=eta_ha, axis_ha=axis_ha, krylov=krylov)
    else:
        lattice, pbc = kspace.structure(calculation)
        text, explicit = kspace.path_arguments(path)
        raw = _native.bloch_path_spectral_function(calculation.native_reference, reference.hamiltonian, problem, state, lattice, list(pbc), eta_ha=eta_ha, path=text, path_points=explicit, irreducible=bool(irreducible), axis_ha=axis_ha, krylov=krylov)
    kpath = None if path is None else KPath.from_native(raw["kpath"])
    audit = raw.get("audit")
    if kpath is not None and not kpath.complete:
        warnings.warn(f"the band path does not pass through {', '.join(kpath.missing)} on this k-mesh: the spectral function is resolved at the mesh points on the path only (use a mesh that contains them)", RuntimeWarning, stacklevel=3)
    if audit is not None and not audit["symmetric"]:
        warnings.warn(f"the state is not symmetric under the point group of the crystal: its spectral function at k = {audit['image']} differs from that of the irreducible point {audit['representative']} by {audit['residual']:.3g} (relative L1 over the axis), yet irreducible=True gave the irreducible point's spectrum to all of its star; resolve the full path with irreducible=False", RuntimeWarning, stacklevel=3)
    poles = {k: (np.asarray(raw[k]) if k not in ("energies",) else _native.to_user_units(np.ascontiguousarray(raw["energies"], dtype=float), "energy")) for k in ("energies", "weights", "k", "orbital", "spin", "addition")}
    return SpectralFunction(
        kpoints=np.asarray(raw["kpoints"]),
        energies=_native.to_user_units(np.ascontiguousarray(raw["axis_ha"], dtype=float), "energy"),
        values=_native.energy_to_hartree(np.ascontiguousarray(raw["values"], dtype=float), "eV"),
        eta=float(eta), poles=poles, sum_rule=np.asarray(raw["sum_rule"]),
        dominant_energies=_native.to_user_units(np.ascontiguousarray(raw["dominant_energy"], dtype=float), "energy"),
        dominant_weights=np.asarray(raw["dominant_weight"]),
        removal_edge=_native.to_user_units(float(raw["removal_edge_ha"]), "energy"),
        addition_edge=_native.to_user_units(float(raw["addition_edge_ha"]), "energy"),
        chemical_potential=_native.to_user_units(float(raw["chemical_potential_ha"]), "energy"),
        gap=_native.to_user_units(float(raw["gap_ha"]), "energy"),
        ground_energy=_native.to_user_units(float(raw["ground_energy_ha"]), "energy"),
        mesh=tuple(cell["mesh"]), kpath=kpath, audit=audit)


def primitive_shells(calculation):
    """``(primitive atom, l)`` of every primitive orbital, the PDOS grouping key."""
    cell = supercell(calculation)
    return list(zip(cell["primitive_atom"], cell["primitive_l"]))


def supercell_stress(result):
    """Return Voigt stress (Ha/Bohr^3) and populate ``result.stress_details``."""
    if result._problem is not None:
        states = result._raw.get("states")
        if "execution" in result._raw:
            driver = getattr(result, "_device", lambda: None)()
            if result._reference is None or result._model is None or driver is None:
                raise ValueError("device stress needs the molecular reference and the calculator that ran the circuit")
            from .device_forces import device_stress
            sigma, result.stress_details = device_stress(result, driver)
            return sigma
        if result._reference is None or result._model is None or not (states is not None or "state" in result._raw):
            raise ValueError("variational stress needs a supercell state, model, and retained reference")
        common = dict(indices=[int(i) for i in result._raw["indices"]], parameters=np.ascontiguousarray(result._raw["parameters"], dtype=float), product_form=result.solver.ansatz.product_form)
        raw = (
            result._reference.quantum_subspace_stress(result._problem, result._model, [float(w) for w in result._raw["weights"]], np.ascontiguousarray(states[0]), **common)
            if states is not None else
            result._reference.quantum_stress(result._problem, result._model, np.ascontiguousarray(result._raw["state"]), **common)
        )
        result.stress_details = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in raw.items()}
        return raw["sigma"]
    if result._reference is not None:
        raw = result._reference.stress()
        result.stress_details = {k: v for k, v in raw.items() if not isinstance(v, np.ndarray)}
        return raw["sigma"]
    raise ValueError("stress tensor requires a periodic crystal calculation")
