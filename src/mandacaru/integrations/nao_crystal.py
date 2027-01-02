"""The all-electron ``NAO`` and ``PAW-NAO`` ground states of a crystal: the request, the result views.

``Mandacaru(method="dft", basis="NAO" | "PAW-NAO", kpts=...)`` on a periodic structure solves the
Kohn-Sham problem on the atom-centered grid of one cell. The numerics are in Rust
(``mandacaru_molecular::atom_centered::periodic``); this module builds the request and hands the
solution back as a result. What the route does not build raises by name.
"""

from __future__ import annotations

import json, warnings
import numpy as np
from .. import _native
from ..results import CalculationResult
from ..units import to_bohr
from .bloch import check_geometry
from .nao_field import volumetric_field
from .nao_spectrum import moments, partial_charges

NAME = "NAO"


def is_route(driver, geometry) -> bool:
    """Whether ``geometry`` is a crystal of a ``NAO`` or ``PAW-NAO`` calculation."""
    return geometry is not None and any(geometry.pbc) and (bool(getattr(driver, "_is_paw_nao", False)) or ((spec := getattr(driver, "_basis_spec", None)) is not None and spec.get("name") == NAME))


def route(driver, geometry, base):
    """The run route of a ``NAO`` or ``PAW-NAO`` crystal (``base`` elsewhere)."""
    if not is_route(driver, geometry):
        if getattr(driver, "_solvent_options", None) and driver.method != "dft" and geometry is not None and any(geometry.pbc):
            raise NotImplementedError("an implicit solvent in a crystal beyond method='dft' is built for NAO only; the plane-wave and PAW-LCAO crystals have no Hartree-Fock reaction field")
        return base
    if getattr(driver, "_is_paw_nao", False):
        _native.paw_nao_crystal_refusals(driver._precision, driver.method, driver._periodic_options.get("smearing", "fermi-dirac"), bool(driver._constructor_options.get("spin_orbit")), geometry.moment_vectors is not None, bool(driver._solvent_options), bool(driver._electric_field_options), driver._hubbard_u is not None, driver._scf_options.get("excited_state") is not None, driver._embedding is not None, driver._save_state is not None or driver._load_state is not None)
        return "periodic_dft"
    _native.nao_crystal_refusals(driver._constructor_options, driver.method, driver._periodic_options.get("smearing", "fermi-dirac"), list(geometry.pbc), list(geometry.magnetic_moments), geometry.moment_vectors is not None)
    if driver.method in ("dft", "rhf", "uhf", "ghf"): return "periodic_dft"
    check_geometry(driver, geometry)
    keys = ("numbers", "positions", "cell", "spec_json", "mesh", "charge", "precision", "ghosts", "gamma", "tolerance", "max_iterations", "pbc", "spin_orbit", "solvent_json") + (("hubbard_u",) if driver._embedding is not None else ())
    request, factorize = {k: v for k, v in _request(driver, geometry).items() if k in keys}, driver._basis_spec.get("spin_orbit") and driver._two_body_representation != "dense"
    if factorize: request["factorization"] = (None if driver._active_spec is None else json.dumps(driver._active_spec), driver._two_body_truncation_ha)
    model, _, driver.n_supercells, *report = (_native.nao_crystal_embedded_model(driver.context, embedding=driver._embedding, **request) if driver._embedding is not None else _native.nao_crystal_model(driver.context, **request))
    driver._embedded, driver._nao_bloch, driver._finite_size = (report[0], None, None) if driver._embedding is not None else (None, report[0], ("crystal", report[1]) if report[1] is not None else None)
    for energy, degeneracy in model.unframed_levels:
        warnings.warn(f"the {degeneracy}-fold degenerate level at {energy:.6f} Ha of the crystal has no operator that fixes its orbitals: a truncated ansatz or an active space that cuts it depends on the eigensolver's choice", RuntimeWarning, stacklevel=3)
    if not factorize:
        model = model if driver._active_spec is None else model.active_space(json.dumps(driver._active_spec))
        model = model if driver._two_body_representation == "dense" else model.double_factorized(driver._two_body_truncation_ha)
    driver._supplied_model = model
    return "supplied_quantum"


def _request(driver, geometry):
    from .ase import atoms_from_geometry
    from ..models.setup import monkhorst_pack_kpts
    atoms, (size, gamma, _), options = atoms_from_geometry(geometry), monkhorst_pack_kpts(driver._kpts_spec), driver._periodic_options
    return dict(
        pbc=[bool(p) for p in geometry.pbc], numbers=[int(z) for z in atoms.numbers], positions=np.ascontiguousarray(to_bohr(atoms.positions), dtype=float).tolist(), cell=np.ascontiguousarray(to_bohr(np.asarray(atoms.cell)), dtype=float).tolist(), spec_json=json.dumps({**driver._basis_spec, **({"fit": json.loads(driver._two_body_fit)} if driver._two_body_fit else {})}), functional="hf" if driver.method in ("rhf", "uhf", "ghf") else driver.xc, mesh=[int(n) for n in size], gamma=bool(gamma), unrestricted=driver.method == "uhf" or driver._unrestricted, charge=float(driver._charge), precision=driver._precision, project_translation=driver._project_translation is True, symmetry=bool(driver._periodic_symmetry), free_moment=bool(driver._periodic_options.get("free_moment", False)), moments=[float(v) for v in geometry.magnetic_moments],
        **({"spin_orbit": True} if driver._basis_spec.get("spin_orbit") else {}), **({"ghf": True} if driver.method == "ghf" else {}), **({"moment_vectors": geometry.moment_vectors.tolist()} if geometry.moment_vectors is not None else {}), **({"smearing_ha": float(options["width_ha"])} if "width_ha" in options else {}), **({"exxdiv_treatment": options["exxdiv_treatment"]} if (driver._constructor_options.get("exxdiv_treatment") is not None or driver._constructor_options.get("gygi_baldereschi") is not None) else {}), **{k: options[k] for k in ("tolerance", "max_iterations", "smearing", "multigrid_scf", "mixing", "spin_mixing", "history", "algorithm", "kerker_q0", "level_shift", "initial_guess", "preconditioner", "resta_eps0") if k in options}, **({"eigensolver": eig} if (eig := (driver._constructor_options.get("periodic_scf_options") or {}).get("eigensolver") or (None if driver._constructor_options.get("eigensolver") in (None, "auto") else driver._constructor_options.get("eigensolver"))) is not None else {}), **({"ghosts": list(geometry.ghosts)} if geometry.ghosts else {}), **({"hubbard_u": driver._hubbard_u} if driver._hubbard_u is not None else {}), **({"solvent_json": json.dumps(driver._solvent_options)} if driver._solvent_options else {}))


def _paw_request(driver, geometry):
    from ase.data import chemical_symbols
    from .ase import atoms_from_geometry
    from .basis_recipe import element_recipe
    from ..models.datasets import _warn_functional_mismatch
    from ..models.setup import monkhorst_pack_kpts
    from ..pseudopotentials.environment import with_functional_set
    from ..pseudopotentials.families import lookup_family
    spec = {"name": driver.basis} if isinstance(driver.basis, str) else driver.basis
    family = lookup_family(spec["name"])
    opts, (atoms, (size, gamma, _), popts) = with_functional_set(family.name, family.resolved_options({k: v for k, v in spec.items() if k != "name"}), driver.xc), (atoms_from_geometry(geometry), monkhorst_pack_kpts(driver._kpts_spec), driver._periodic_options)
    symbols = [chemical_symbols[int(z)] for z in atoms.numbers]; unique = list(dict.fromkeys(symbols))
    datasets = [family.get(s, opts.get("paw_dataset")) for s in unique]
    _warn_functional_mismatch(datasets, driver.xc); driver._basis_report = dict(options=opts, species=dict(zip(unique, datasets)))
    return dict(pbc=[bool(p) for p in geometry.pbc], numbers=[int(z) for z in atoms.numbers], positions=np.ascontiguousarray(to_bohr(atoms.positions), dtype=float).tolist(), cell=np.ascontiguousarray(to_bohr(np.asarray(atoms.cell)), dtype=float).tolist(), dataset_paths=[str(ds.source) for ds in datasets], atoms_species=[unique.index(s) for s in symbols], recipes_json=[json.dumps(element_recipe(family, opts, s, None)) for s in unique], integration_level=int(opts["integration_level"]), functional=driver.xc, mesh=[int(n) for n in size], gamma=bool(gamma), unrestricted=bool(driver._unrestricted), charge=float(driver._charge), precision=driver._precision, project_translation=driver._project_translation is True, free_moment=bool(popts.get("free_moment", False)), moments=[float(v) for v in geometry.magnetic_moments], **({"smearing_ha": float(popts["width_ha"])} if "width_ha" in popts else {}), **{k: popts[k] for k in ("tolerance", "max_iterations", "smearing", "mixing", "history", "kerker_q0", "preconditioner", "resta_eps0") if k in popts})


class NaoCrystalResult(CalculationResult):
    """The result of a ``NAO`` or ``PAW-NAO`` crystal: the energy, the levels, the forces and the stress."""
    def _refused(self, *args, **kwargs): raise NotImplementedError("this analysis is not implemented for periodic PAW-NAO / NAO crystals")
    natural_orbitals, dipole_moment, default_charge_method, volumetric_field = _refused, _refused, "mulliken", lambda self, *a, **k: volumetric_field(self, *a, **k)  # noqa: E731

    def _run(self, atomic_units, **o):
        if "dataset_paths" in self._request: raise NotImplementedError("linear-response excitations and dielectric function are not implemented for periodic PAW-NAO yet")
        scale, unit = _native.to_user_units(1.0, "energy", atomic_units=atomic_units), "Ha" if atomic_units else "eV"
        if o.get("kernel") == "bse" and "crystal_state" in self._raw:
            qp, keys = o.get("qp_eigenvalues"), ("num_states", "approximation", "spin", "bands", "scissor", "dielectric", "energies", "damping", "direction", "krylov")
            return self._raw["crystal_state"].bse(energy_scale=scale, unit=unit, qp_eigenvalues=None if qp is None else np.asarray(qp, dtype=float).tolist(), **{k: o[k] for k in keys if k in o})
        return _native.nao_crystal_excitations(self.context, **{**self._request, **o}, energy_scale=scale, unit=unit)

    response = lambda self, _r, atomic_units, **o: self._run(atomic_units, **{**o, "kernel": o.get("kernel") or "adiabatic"})["excitations"]  # noqa: E731
    dielectric = lambda self, _r, atomic_units, **o: self._run(atomic_units, dielectric=True, **{"approximation": "tda" if o.get("kernel") == "bse" else "casida", **o})["dielectric"]  # noqa: E731
    propagate = lambda self, _r, atomic_units, **o: self._refused() if "dataset_paths" in self._request else _native.nao_crystal_real_time(self.context, **{**self._request, **o}, atomic_units=atomic_units)  # noqa: E731
    magnetic_moments, partial_charges = (lambda self, **_: self._refused() if "dataset_paths" in self._request else moments(self)), (lambda self, method="mulliken", **_: self._refused() if "dataset_paths" in self._request else partial_charges(self, method))  # noqa: E731

    def _derivatives(self, key):
        if key not in self._raw:
            want_stress = key == "stress_hartree_bohr3" or bool(getattr(self, "_want_stress", False))
            self._raw.update(self._raw["crystal_state"].derivatives(stress=want_stress) if "crystal_state" in self._raw else _native.nao_crystal(self.context, forces=True, stress=want_stress, **self._request))
        return self._raw[key]

    def forces(self, *, internal=False, project_translation=False, root=0):
        if internal or root: raise NotImplementedError("the forces of a NAO crystal are Cartesian, of the ground state")
        return _native.to_user_units(np.ascontiguousarray(self._derivatives("forces_hartree_bohr"), dtype=float), "force", atomic_units=False, plus=self._dispersion_forces())

    stress = lambda self, voigt=True: _native.to_user_units(np.ascontiguousarray(self._derivatives("stress_hartree_bohr3"), dtype=float), "stress", plus=self._dispersion_stress(), voigt=bool(voigt))  # noqa: E731
    eigenvalues_hartree = property(lambda self: np.asarray(self._raw["eigenvalues_hartree"], dtype=float))


def solve(driver, geometry):
    """Solve the ``NAO`` or ``PAW-NAO`` ground state of the crystal ``geometry`` and return the result."""
    req_derivs = driver._session.requested_derivatives()
    prep = bool(req_derivs.get("forces") or req_derivs.get("stress"))
    if getattr(driver, "_is_paw_nao", False):
        request = _paw_request(driver, geometry)
        with driver._stage("self-consistent field (SCF)"):
            solved = _native.paw_nao_crystal(driver.context, prepare_derivatives=prep, atomic_units=driver._atomic_units, **request)
    else:
        request = _request(driver, geometry)
        warm_key, prev = _native.nao_warm_start_key(request), getattr(driver, "_last_nao_state", None)
        guess_state = prev[1] if (driver._load_state is None and prev is not None and prev[0] == warm_key) else (None if (setattr(driver, "_last_nao_state", None), prev is not None and driver.context.release_freed_memory()) else None)
        with driver._stage("self-consistent field (SCF)"):
            solved = _native.nao_crystal(driver.context, prepare_derivatives=prep, save_state=driver._save_state, load_state=driver._load_state, guess_state=guess_state, atomic_units=driver._atomic_units, excited_state=driver._scf_options.get("excited_state"), **request)
        if "crystal_state" in solved and solved.get("converged"): driver._last_nao_state = (warm_key, solved["crystal_state"].warm_start())
    result = NaoCrystalResult(method=driver.method, context=driver.context, atomic_units=driver._atomic_units, raw=dict(solved, energy=solved["energy_hartree"], free_energy=solved["energy_hartree"]), dispersion=driver._dispersion(geometry))
    result._request, result._want_stress = request, bool(req_derivs.get("stress"))
    return result


def hubbard_response(driver, result, alpha, scale, unit, self_consistent):
    """The linear-response ``U`` per element of the ``hubbard_u`` shells of the crystal's state."""
    return _native.nao_crystal_hubbard_response(driver.context, hubbard_u=driver._hubbard_u, alpha_hartree=float(alpha), energy_scale=scale, unit=unit, self_consistent=bool(self_consistent), **{k: v for k, v in result._request.items() if k not in ("project_translation", "ghosts", "hubbard_u")})


def write_log(targets, driver, result, geometry, *, live_emitted=frozenset(), header_written=False, scf_clock_times=()):
    """The blocks of a ``NAO`` or ``PAW-NAO`` crystal run in ``targets``."""
    from ..models.radial import ZETA_NAMES
    from ..utils.logging import Logger
    from .reporting import write_solvation, write_system
    raw, spec = result._raw, driver._basis_spec
    with Logger(targets, n_qubits=None, append=True if header_written else None, banner=not header_written, advance_step=not header_written) as log:
        if not header_written: write_system(log, geometry)
        if "BASIS" not in live_emitted:
            bname, opts = ("PAW-NAO", driver._basis_report["options"]) if spec is None else (NAME, spec)
            bsize = opts.get("size", "DZP") if spec is None else next(name for name, counts in ZETA_NAMES.items() if counts == (spec["n_zeta"], spec["n_polarization"]))
            log.write_basis({"name": bname, "size": bsize, "integration_level": opts.get("integration_level", 1), **({k: opts[k] for k in ("radial_grid", "angular_pruning", "partition") if k in opts}), **({k: opts[k] for k in ("radial_points", "angular_degree") if opts.get(k) is not None}), "m_orbitals": raw["m_orbitals"], "n_points": raw["n_points"], "precision": driver._precision, "integration_grid": "atom-centered (grid_spacing ignored for integration)"})
        if "SCF SETUP" not in live_emitted:
            log.write_block("SCF SETUP", {"functional": (req := result._request)["functional"], "scf_eigensolver": req.get("eigensolver", "direct"), "scf_mixer": req.get("algorithm", "pulay-diis"), "scf_initial_guess": req.get("initial_guess") or ("sap" if driver._precision == "float64" else "hcore"), "scf_preconditioner": req.get("preconditioner") or (f"kerker (q0={req['kerker_q0']})" if req.get("kerker_q0") else ("resta (q0=0.68, eps0=10.0)" if driver._precision == "float64" and req["functional"] not in ("hf", "hse06", "pbe0", "b3lyp", "b2plyp", "pbe0-dh", "hse06-dh") else "none")), "mesh": str(tuple(req["mesh"])), "nk_full": len(raw["kpoints_fractional"]), "nk_ibz": len(raw["ibz_kpoints_fractional"]), "symmetry_operations": raw["symmetry_operations"], "n_points": raw["n_points"], "m_orbitals": raw["m_orbitals"], "bloch_memory_mib": f"{raw['bloch_memory_mib']:.3f}", "compute_device": driver.context.compute_device()})
        if "SCF ITERATIONS" not in live_emitted: log.write_scf_iterations(raw.get("scf_iterations", ()), result.energy_unit, energy_name="free_energy", clock_times=scf_clock_times)
        log.write_block("SCF SUMMARY", {"converged": result.success, "iterations": raw["n_iterations"], f"energy_{result.energy_unit}": result.optimal_energy, **({"multigrid_scf": raw["multigrid_scf"]} if raw.get("multigrid_scf") else {})}, framed=True)
        write_solvation(log, result)
