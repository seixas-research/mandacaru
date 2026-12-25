"""The plane-wave PAW ground state of a crystal: the basis option, its refusals, the request, the log.

``Mandacaru(method="dft", basis={"name": "planewave", "cutoff_energy": 500.0})`` solves the
Kohn-Sham problem of a periodic structure in a basis of plane waves up to the kinetic energy
``cutoff_energy`` (eV), with the PAW datasets of the PAW-LCAO libraries. The numerics (the
projectors, the block Davidson solver, the density, the grid that fits the cutoff and the
self-consistency) are in Rust (``mandacaru_periodic::plane_waves``); this module validates the
options, builds the crystal request the Rust setup reads, hands the solution back as a result and
writes its log blocks. What the route does not build raises by name here, before any calculation:
it never runs another basis instead.
"""

from __future__ import annotations

import json

from .. import _native
from ..resources import parse_parallelization
from ..results import CalculationResult

NAME = "planewave"
#: What ``periodic_scf_options`` may carry here: the options the plane-wave SCF reads.
SCF_KEYS = tuple(_native.PLANE_WAVE_SCF_KEYS)


def parse(basis, grid_given):
    """The plane-wave specification of a ``basis`` option, or ``None`` when it is another basis.

    The keys, the cutoff (eV) and the datasets' family are validated in Rust (``engine::plane_waves``);
    ``grid_given`` records that the user chose the grid (``grid`` or ``grid_spacing``), otherwise the
    grid follows the cutoff.
    """
    from ..pseudopotentials.families import lookup_family

    spec = _native.plane_wave_basis(basis, grid_given)
    if spec is not None:
        spec["family"] = _native.plane_wave_family(getattr(lookup_family(spec["family"]), "name", None), repr(spec["family"]))
    return spec


def validate(driver, opts, atoms):
    """Refuse every option of the calculator, and the ``atoms`` given with it, that the plane-wave
    route does not build; a calculator of another basis passes."""
    if driver._plane_waves is None:
        return
    parse_parallelization(opts["parallelization"], levels=("kpts", "threads"))  # the solver runs k-point lanes and threads
    _native.plane_wave_refusals(
        opts, driver.method, driver.xc, driver._vdw, driver._solvent_options,
        driver._electric_field_options, driver._n_electrons, driver._charge,
    )
    if atoms is not None:
        require_cell(driver, atoms)


def dataset_basis(basis):
    """The PAW-LCAO basis whose datasets the plane-wave ``basis`` reads: what ``hubbard_u`` checks its
    shells against (the correlated shell is a partial wave of the dataset, in either basis)."""
    return {"name": basis.get("family", "PAW-LCAO"), "paw_dataset": basis.get("paw_dataset")}


def require_cell(driver, structure):
    """Whether the plane-wave basis solves ``structure`` as a cluster in its box (periodic along no
    axis, in a cell of its own: Gamma only, no stress); a crystal is periodic along all three. Any
    other boundary, or no cell, raises (``engine::plane_waves::cluster``)."""
    if driver._plane_waves is None:
        return False
    return _native.plane_wave_cluster(None if structure is None else ([bool(flag) for flag in structure.pbc], bool(structure.cell.any())))


#: The message of every analysis that reads an orbital crystal (bands, DOS, charges, Wannier, response).
ANALYSIS = "this analysis reads an orbital crystal: not available for basis planewave"


def refuse_analysis(calculation):
    """``calculation``, or a ``ValueError`` when its basis is plane waves: the analyses of an
    orbital crystal (bands, DOS, charges, Wannier functions, response) read matrices it has not."""
    if getattr(calculation, "_plane_waves", None) is not None:
        raise ValueError(ANALYSIS)
    return calculation


def refuse_properties(driver, properties):
    """Charges and moments of a plane-wave calculation raise ``ValueError``. The forces and the
    stress are asked of the solve: once wanted they are formed with every later solve, and a result
    kept without them is solved again — never discarding derivatives already computed on the kept state."""
    if driver._plane_waves is None:
        return
    if "charges" in properties or "magmoms" in properties:
        raise ValueError(ANALYSIS)
    pw_raw = getattr(driver.result, "_raw", {}).get("plane_wave_basis", {}) if driver.result is not None else {}
    raw_keys = {"forces": "forces_hartree_bohr", "stress": "stress_hartree_bohr3"}
    for name in ("forces", "stress"):
        if name in properties:
            driver._plane_waves[name] = True
            if name not in driver.results and raw_keys[name] not in pw_raw:
                driver.results.clear()


class PlaneWaveResult(CalculationResult):
    """The result of a plane-wave run: the energy, the levels and the log; every view of an orbital
    crystal raises ``ValueError`` by name."""

    def _refused(self, *args, **kwargs):
        raise ValueError(ANALYSIS)

    partial_charges = magnetic_moments = natural_orbitals = volumetric_field = _refused

    def stress(self, voigt=True):
        """The stress (eV/Angstrom^3, ASE Voigt order or 3 x 3) at the fixed set of plane waves of the
        solve; the slope of the energy at a fixed cutoff differs from it by the basis-change stress,
        which vanishes as the cutoff grows."""
        import numpy as np

        return np.array(
            _native.to_user_units(
                np.ascontiguousarray(self._raw["plane_wave_basis"]["stress_hartree_bohr3"]),
                "stress",
                voigt=bool(voigt),
            ),
            copy=True,
        )

    def forces(self, *, internal=False, project_translation=False, root=0):
        """The force on every atom (eV/Angstrom): the derivative of the free energy at the converged
        state (the Hellmann-Feynman theorem; the plane waves do not move with the atoms). A molecule
        in a box has the net force removed as every molecule does (``project_translation``)."""
        import numpy as np

        if internal or root:
            raise NotImplementedError("the forces of a plane-wave calculation are Cartesian, of the ground state")
        gradient = np.ascontiguousarray(self._raw["plane_wave_basis"]["forces_hartree_bohr"])
        if project_translation:
            gradient = self.context.remove_force_translation(gradient)
        return _native.to_user_units(gradient, "force", atomic_units=False)


def solve(driver, geometry):
    """Solve the plane-wave ground state of ``geometry`` and return the result of the run.

    The crystal request is the one of the orbital crystal (``setup_block.setup_request``), mesh
    reduction included; the grid is the one that fits the cutoff unless the user chose
    it; the solve is ``_native.plane_wave_ground_state``.
    """
    from ..pseudopotentials.environment import with_functional_set
    from ..pseudopotentials.families import lookup_family
    from ..structure import initial_moments
    from .ase import atoms_from_geometry
    from .setup_block import setup_request, spin_orbit_symbols

    isolated = require_cell(driver, geometry)
    atoms = atoms_from_geometry(geometry)
    family = lookup_family(driver._plane_waves["family"])
    basis = driver._basis
    options = with_functional_set(family.name, family.resolved_options({"paw_dataset": basis.get("paw_dataset")}), driver.xc)
    spinor = bool(spin_orbit_symbols(atoms, options, family.name))
    driver._drop_crystal()
    request, paths = setup_request(driver, atoms, family, options, initial_moments(atoms, spinor=spinor, unrestricted=driver._unrestricted), spinor)
    with driver._stage("self-consistent field (SCF)"):
        solved = _native.plane_wave_ground_state(
            driver.context, json.dumps(request), paths, _native.plane_wave_cutoff(driver._plane_waves["cutoff_energy"]),
            fit_grid=not driver._plane_waves["grid_given"], **{name: True for name in ("forces", "stress") if driver._plane_waves.get(name)},
            **{key: driver._periodic_options[key] for key in SCF_KEYS if key in driver._periodic_options},
            **driver._plane_waves.get("wanted", {}), isolated=isolated, exxdiv_treatment=driver._periodic_options.get("exxdiv_treatment", "none"), save_state=None if driver._save_state is None else str(driver._save_state),
            load_state=None if driver._load_state is None else str(driver._load_state),
        )
    raw = dict(
        converged=solved["converged"], extrapolated_energy=solved["extrapolated_energy_hartree"],
        free_energy=solved["free_energy_hartree"], energy=solved["energy_hartree"], plane_wave_basis=solved,
        magnetic_moment=solved["magnetic_moment"],
    )
    return PlaneWaveResult(method=driver.method, context=driver.context, raw=raw, atomic_units=driver._atomic_units)


def basis_report(driver, geometry, result):
    """``(fields, tables)`` of the ``[BASIS]`` block of a plane-wave calculation.

    The cutoff, the plane-wave counts and the bands are stated here only; the datasets are those of
    the PAW-LCAO library the calculation read, in the lines of an orbital crystal.
    """
    from ase.data import chemical_symbols

    from .basis_report import _dataset_fields, _dataset_row

    solved = result._raw["plane_wave_basis"]
    symbols = [chemical_symbols[z] for z in geometry.numbers]
    species = driver._basis_report["species"]
    fields = {
        "name": NAME,
        "family": f"PAW (projector augmented waves, the {driver._plane_waves['family'].upper()} datasets) in a basis of plane waves",
        "cutoff_energy": f"{driver._plane_waves['cutoff_energy']:g} eV",
        "plane_waves": " / ".join(str(n) for n in dict.fromkeys(solved["plane_waves"])) + " per k-point",
        "bands": solved["eigenvalues_hartree"].shape[-1],
        "grid_nodes": " x ".join(str(n) for n in solved["grid_shape"]),
    }
    _dataset_fields(driver, species, fields)
    if solved.get("stress_below_cutoff"):
        fields["warning"] = (
            f"the stress is formed at the fixed set of plane waves of {fields['cutoff_energy']}; below "
            f"{solved['stress_cutoff_ev']:.0f} eV it differs from the slope of the energy by more than "
            "0.1 GPa for silicon (harder datasets need more)"
        )
    fields["precision"] = driver._precision
    rows = [_dataset_row(s, species[s]) for s in dict.fromkeys(symbols)]
    return fields, {"datasets": [("element", "Z", "valence_e", "l_max", "r_cut_bohr", "file", "sha256"), *rows]}


def write_log(targets, driver, result, geometry, *, live_emitted=frozenset(), header_written=False, scf_clock_times=()):
    """The blocks of a plane-wave run in ``targets``: ``[SYSTEM]``, ``[BASIS]``, ``[SCF SETUP]``, ``[SCF ITERATIONS]`` and ``[SCF SUMMARY]``."""
    from ase.data import chemical_symbols

    from ..utils.logging import Logger

    solved = result._raw["plane_wave_basis"]
    with Logger(targets, n_qubits=None, append=True if header_written else None, banner=not header_written, advance_step=not header_written) as log:
        if not header_written:
            log.write_system(
                symbols=[chemical_symbols[z] for z in geometry.numbers], positions=geometry.positions,
                units=geometry.units, cell=geometry.cell, pbc=geometry.pbc,
                magmoms=(geometry.magnetic_moments if geometry.moment_vectors is None else geometry.moment_vectors),
            )
        log.write_basis(*basis_report(driver, geometry, result))
        log.write_block("SCF SETUP", {
            "functional": driver.xc,
            "cutoff_energy_eV": driver._plane_waves["cutoff_energy"],
            "kpoints": len(solved["plane_waves"]),
            "spin_polarized": bool(driver._unrestricted),
            "precision": driver._precision,
            "compute_device": driver.context.compute_device(),
        })
        if "SCF ITERATIONS" not in live_emitted and solved.get("scf_iterations"):
            log.write_scf_iterations(solved["scf_iterations"], result.energy_unit, clock_times=scf_clock_times)
        log.write_block("SCF SUMMARY", {
            "converged": result.success, "iterations": solved["iterations"],
            f"energy_{result.energy_unit}": result.optimal_energy,
        }, framed=True)
