"""The analyses of a plane-wave state that exist: the band structure along a path, the density of
states (Gaussian and tetrahedron), its projection on the ``(atom, l)`` channels and the smooth fields on
the grid (the density, the density of one state). They read the levels and the grids of the solve (``_native.plane_wave_ground_state``); every
other analysis of an orbital crystal raises by name (``plane_waves.refuse_analysis``).

The bands along a path are one non-self-consistent diagonalization of the converged Hamiltonian
at the path's k-points, done by the solve that is asked for them: like the forces and the stress,
the path is wanted once and every later solve forms it, so a result kept without it is solved
again.
"""

from __future__ import annotations

import functools

import numpy as np

from .. import _native
from . import kspace as _kspace
from .plane_waves import ANALYSIS


def routed(analysis):
    """The decorator that answers a calculator's analysis by ``analysis`` of this module when its basis
    is plane waves (``analysis(calculation, *args, **kwargs)``) and by the method itself otherwise."""

    def decorate(method):
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            owner = getattr(self, "calculation", self)
            return method(self, *args, **kwargs) if owner._plane_waves is None else analysis(owner, *args, **kwargs)

        return run

    return decorate


def _raw(calculation):
    if calculation.result is None:
        raise RuntimeError("run a calculation before requesting electronic levels or a field")
    return calculation.result._raw["plane_wave_basis"]


def reads(name):
    """The ``routed`` answer of a readout of the levels: the method ``name`` of the solve's
    ``_native.PlaneWaveLevels``, called with the arguments of the getter (units, spin layout and the refusal of
    a spin-exchanging mesh are Rust's)."""
    return routed(lambda calculation, *args, **kwargs: getattr(_raw(calculation)["levels"], name)(*args, **kwargs))


def _solved(calculation, key, value, name):
    """The solve's record with ``name`` in it: the bands of a path or a field are wanted once, like the
    forces and the stress, so a result kept without it (or with another path or state) is solved again."""
    wanted = calculation._plane_waves.setdefault("wanted", {})
    if wanted.get(key) != value or name not in _raw(calculation):
        wanted[key] = value
        calculation.results.clear()
        calculation.calculate(_kspace._atoms(calculation), properties=("energy",))
    return _raw(calculation)


def band_structure(calculation, path=None, npoints=100, correlated=False, **_):
    """The ASE ``BandStructure`` of ``path`` (labels, fractional points or ``None``, as for an orbital
    crystal) at the plane-wave ground state, energies in eV and the Fermi level as reference."""
    from ase.spectrum.band_structure import BandStructure

    if correlated:
        raise NotImplementedError("a correlated band structure needs a quantum method on a crystal")
    bandpath = _kspace.ase_path(calculation, path, npoints)
    solved = _solved(calculation, "path_kpoints", bandpath.kpts.tolist(), "bands_hartree")
    rows = np.ascontiguousarray(solved["bands_hartree"], dtype=float).reshape(solved["spins"], len(bandpath.kpts), -1)
    return BandStructure(bandpath, energies=_native.to_user_units(rows, "energy"), reference=float(_native.to_user_units(float(solved["fermi_hartree"]), "energy")))


def _gaussian(calculation, width, npoints, energies):
    solved = _raw(calculation)
    levels = np.ascontiguousarray(solved["eigenvalues_hartree"], dtype=np.float64)
    weights = np.ascontiguousarray(solved["weights"], dtype=np.float64)
    axis = calculation.context.dos_energy_axis(levels, int(npoints), float(width), energies)
    values = calculation.context.density_of_states(levels, weights, _native.energy_to_hartree(np.ascontiguousarray(axis, dtype=float), "eV"),
                                                   width_ha=_native.energy_to_hartree(float(width), "eV"), spinor=bool(solved.get("spinor", False)))
    return axis, _native.energy_to_hartree(np.ascontiguousarray(values, dtype=float), "eV")


def _tetrahedron(calculation, npoints, energies, kpts, projected):
    """The native tetrahedron density on the whole Gamma-centered mesh ``kpts`` (the calculation's by
    default): the bands are solved on it, one point each, by the solve that is asked for them."""
    spec = kpts if isinstance(kpts, dict) else {"gamma": True, "size": calculation._kpts_spec["size"] if kpts is None else kpts}
    size = list(spec["size"])
    points = [list(map(float, k)) for k in calculation.context.kmesh(size, gamma=spec.get("gamma", True), time_reversal=False)["full"]]
    solved = _solved(calculation, "path_kpoints", points, "bands_hartree")
    levels = np.ascontiguousarray(solved["bands_hartree"], dtype=np.float64).reshape(solved["spins"], len(points), -1)
    weights = np.ascontiguousarray(solved["band_weights"], dtype=np.float64).reshape(solved["spins"], len(points), levels.shape[2], -1)
    raw = _native.tetrahedron_dos(
        calculation.context, size, np.ascontiguousarray(_kspace._atoms(calculation).cell.array, dtype=float), points, levels,
        None if energies is None else np.ascontiguousarray(energies, dtype=float),
        npoints=int(npoints), projections=weights if projected else None, spinor=bool(solved.get("spinor", False)),
    )
    return raw["axis"], raw["dos"], raw.get("projected"), [tuple(shell) for shell in solved["band_shells"]]


def dos(calculation, width=0.1, npoints=2001, energies=None, kpts=None, integration="gaussian", irreducible=False):
    """``(energies, values)`` in eV and states per eV per cell: each level of the solve broadened by a
    Gaussian of standard deviation ``width`` eV (the native broadening of an orbital crystal), or the
    linear tetrahedron method on a whole Gamma-centered mesh."""
    _native.Session.dos_integration(integration, irreducible)
    if irreducible:
        raise NotImplementedError("the irreducible zone is not available for the bands of a plane-wave state")
    if integration == "tetrahedron":
        return _tetrahedron(calculation, npoints, energies, kpts, False)[:2]
    if kpts is not None:
        raise ValueError("a Gaussian density of states of a plane-wave state uses the calculation's own mesh: omit kpts")
    return _gaussian(calculation, width, npoints, energies)


def pdos(calculation, width=0.1, npoints=2001, energies=None, integration="gaussian", kpts=None, irreducible=False):
    """``(energies, {(atom, l): values})`` in eV: the density of states weighted by the all-electron charge of
    each state inside the augmentation sphere of each ``(atom, l)`` channel (``sum <psi|p_i> <phi_i|phi_j> <p_j|psi>``),
    by the tetrahedron method only."""
    _native.Session.dos_integration(integration, irreducible)
    if integration != "tetrahedron" or irreducible:
        raise NotImplementedError("the projected density of a plane-wave state is computed with integration='tetrahedron' on the whole mesh")
    axis, _, values, shells = _tetrahedron(calculation, npoints, energies, kpts, True)
    return axis, {shell: values[:, i] for i, shell in enumerate(shells)}


def volumetric_field(calculation, quantity="density", index=0, *, state=0, component="auto", grid=None, grid_spacing=None):
    """The smooth field of a plane-wave state on the solve's grid as a ``VolumetricField``: ``"density"``
    (the occupied states, summed over the spins) or ``"orbital_density"`` (the density ``|psi|^2`` of band
    ``index`` at k-point ``state``, spin ``component`` ``"auto"``/``"up"`` or ``"down"``; it is not the wave
    function). Both are the smooth valence part of the PAW field, the quantity the molecular PAW-LCAO route
    returns for ``volumetric_field("density")`` (not the all-electron density): ``integral`` is the electrons
    on the grid and ``augmentation_charge`` the charge inside the augmentation spheres that the grid does not
    see, so ``integral + augmentation_charge`` is the valence electron count (one for an orbital density)."""
    from ..analysis.fields import SamplingGrid, VolumetricField
    from ..units import to_bohr

    if grid is not None or grid_spacing is not None:
        raise NotImplementedError("the field of a plane-wave state is sampled on the grid of the solve: omit grid and grid_spacing")
    _raw(calculation)
    orbital = quantity == "orbital_density"
    if quantity == "density":
        solved = _solved(calculation, "density", True, "density")
    elif orbital:
        spin = {"auto": 0, "up": 0, "down": 1}.get(component)
        if spin is None:
            raise ValueError(f"component {component!r} of an orbital density: use 'auto', 'up' or 'down'")
        solved = _solved(calculation, "orbital", (spin, int(state), int(index)), "orbital_density")
    else:
        raise ValueError(f"{ANALYSIS}: a plane-wave state has the fields 'density' and 'orbital_density', not {quantity!r}")
    atoms = _kspace._atoms(calculation)
    shape = tuple(int(n) for n in solved["grid_shape"])
    grid = SamplingGrid(_native.SpatialGrid(shape, [0.0, 0.0, 0.0], np.ascontiguousarray(solved["grid_step_bohr"], dtype=np.float64), periodic=True))
    prefix = "orbital" if orbital else "density"
    return VolumetricField(
        quantity=quantity, data=np.asarray(solved[quantity], dtype=np.float64).reshape(shape), grid=grid,
        numbers=np.asarray(atoms.numbers), positions=np.asarray(to_bohr(atoms.positions)), charges=np.asarray(atoms.numbers, dtype=float),
        units="Bohr^-3", integral=float(solved[f"{prefix}_integral"]), norm=float(solved[f"{prefix}_norm"]),
        n_electrons=1.0 if orbital else float(solved["electrons"]), context=calculation.context, index=int(index) if orbital else None,
        occupation=None, component="real", augmentation_charge=float(solved["orbital_augmentation" if orbital else "augmentation_charge"]),
    )
