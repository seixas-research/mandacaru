"""The request a crystal hands the Rust crystal setup (``periodic::setup``), and what it refuses.

Python only translates the ASE geometry and the calculator's options into the request: lattice
vectors (as columns, in Bohr), grid node counts, atoms, the Monkhorst-Pack mesh the setup reduces
itself, the functional, the basis size and the dataset files. Everything else (basis, projectors,
symmetry, k-point reduction, matrices, PAW spheres) is built in Rust.
"""

from __future__ import annotations

import json
from time import perf_counter

import numpy as np

from .. import _native


def spin_orbit_symbols(atoms, options: dict | None = None, family: str = "paw-lcao") -> list:
    """The chemical symbols of ``atoms`` whose datasets (of ``options``' ``paw_dataset``) carry a
    spin-orbit term, sorted; empty on a scalar set. The datasets are cached, one load per element."""
    from ..pseudopotentials.families import resolve_family
    from ..pseudopotentials.paw import get_paw

    options = resolve_family(family).resolved_options(dict(options or {}))
    return sorted(s for s in set(atoms.get_chemical_symbols())
                  if getattr(get_paw(s, options.get("paw_dataset")), "has_spin_orbit", False))


def native_setup(driver, atoms, family, options, moments, spinor, start):
    """Set the crystal up with the Rust builder (``Context.periodic_problem_from_request``)."""
    request, dataset_paths = setup_request(driver, atoms, family, options, moments, spinor)
    driver.periodic_problem = driver.context.periodic_problem_from_request(json.dumps(request), dataset_paths)
    # The automatic filter and ion width follow the grid step of the first cell at a grid count and
    # species; the later cells of a fixed-count scan hold them (``setup_request``).
    driver.__dict__.setdefault("_held", {}).setdefault((*request["grid_shape"], atoms.get_chemical_formula()), driver.periodic_problem.discretization)
    driver._orbital_groups = driver.periodic_problem.orbital_groups
    # The log states the cutoff the setup resolved (the Nyquist wave vector of the grid for "auto"),
    # not the absence of the option.
    if (pins := driver.periodic_problem.discretization) is not None and driver._basis_report["options"].get("filter_cutoff") is not False:
        driver._basis_report["cutoff"] = pins[0]
    driver._geometry_seconds = perf_counter() - start


def setup_request(driver, atoms, family, options, moments, spinor):
    """The request of the Rust crystal setup and its dataset files, from the calculator's options."""
    if options.get("diffuse"):
        from ..pseudopotentials.diffuse import refuse_crystal
        refuse_crystal(options.get("diffuse"))
    from ..units import to_bohr
    from ..integrals import Grid
    from ..models.setup import monkhorst_pack_kpts
    from ..pseudopotentials.paw import get_paw

    cell = atoms.cell.array
    if driver._explicit_grid is None:
        # `center=None`: the Rust grid centers itself on the middle of the cell.
        g = Grid(center=None, box_size=0.0,
                 grid_spacing=driver._grid_spacing, units="angstrom", cell=cell, periodic=True)
    else:
        g = driver._explicit_grid

    size, gamma, _ = monkhorst_pack_kpts(driver._kpts_spec)
    symbols = list(atoms.symbols)
    ghosts_opt = options.get("ghosts")
    extra = {g["symbol"] for g in (ghosts_opt or ()) if isinstance(g, dict)}
    unique_species = sorted(set(symbols) | extra)
    datasets = [get_paw(s, options.get("paw_dataset"), xc="hf" if driver.method in ("rhf", "uhf", "ghf") else driver.xc) for s in unique_species]
    from ..models.datasets import _warn_functional_mismatch
    _warn_functional_mismatch(datasets, "hf" if driver.method in ("rhf", "uhf", "ghf") else driver.xc)

    atoms_spec = []
    ghost_flags = atoms.arrays.get("ghost")
    scaled = _native.fractional_coordinates(
        np.ascontiguousarray(cell, dtype=float), np.ascontiguousarray(atoms.positions, dtype=float),
        [bool(p) for p in atoms.pbc], True)
    for i, symbol in enumerate(symbols):
        species_idx = unique_species.index(symbol)
        m = moments[i].tolist() if hasattr(moments, "__getitem__") else 0.0
        entry = {
            'species': species_idx,
            'symbol': symbol,
            'fractional': [float(x) for x in scaled[i]],
            'moment': m,
        }
        if ghost_flags is not None and bool(ghost_flags[i]):
            entry['ghost'] = True
        atoms_spec.append(entry)

    dataset_paths = [ds.source for ds in datasets]
    # The Rust setup holds the lattice vectors as COLUMNS (``periodic::setup::parse``); ASE's cell
    # holds them as rows, so the request carries the transpose. A symmetric cell hides the swap.
    lattice_bohr = to_bohr([float(x) for column in zip(*cell) for x in column]).tolist()
    # Each element's size travels in its recipe; the global name only has to be a valid one.
    from ..models.radial import DEFAULT_NAO_SIZE as default
    basis_size = named.upper() if isinstance(named := options.get("size", default), str) else default
    request = {
        'lattice': lattice_bohr, 'grid_shape': list(getattr(g, "shape", g)), 'atoms': atoms_spec,
        # The Rust setup reduces the mesh itself: by the operations that keep it, then time
        # reversal; a magnetic crystal by the operations that keep its moments (its magnetic
        # group, for a spinor one). A hybrid too, when they beat time reversal.
        'mesh': {'size': list(map(int, size)), 'gamma': bool(gamma)}, 'functional': "hf" if driver.method in ("rhf", "uhf", "ghf") else driver.xc,
        'precision': driver._precision, 'basis_size': basis_size, 'spinor': spinor,
        'spin': driver._unrestricted, 'symmetry': driver._periodic_symmetry,
        'charge': float(getattr(driver, "_charge", 0.0)),
        # raw (default) or dual projectors; the option is validated with the family's options
        'projector_basis': options.get("projector_basis", "raw"),
    }
    from .basis_recipe import element_recipe
    from .filter_cap import crystal_filter_wavevector
    cutoff, capped = crystal_filter_wavevector(family.resolved_options(options).get("filter_cutoff"), lattice_bohr, request["grid_shape"])
    held = cutoff is None and options.get("filter_cutoff") is not False and driver.__dict__.get("_held", {}).get((*getattr(g, "shape", g), atoms.get_chemical_formula()))
    cutoff = held[0] if held else cutoff
    recipe_cutoff = None if options.get("filter_cutoff") is False else ("auto" if cutoff is None else float(cutoff))
    request["recipes"] = {symbol: element_recipe(family, options, symbol, recipe_cutoff)
                          for symbol in unique_species}
    if cutoff is not None: request["filter_cutoff"] = float(cutoff)
    if held: request["sigma"] = float(held[1])
    if (hubbard_u := getattr(driver, "_hubbard_u", None)) is not None:
        request["hubbard_u"] = json.loads(hubbard_u) if isinstance(hubbard_u, str) else hubbard_u
    if (s := getattr(driver, "_solvent_options", None)): request.update({("temperature" if k == "electrolyte_temperature" else k): v for k, v in s.items()})
    if (ef := getattr(driver, "_electric_field_options", None)): request.update(ef)
    if ghosts_opt is not None:
        request["ghosts"] = [{"species": unique_species.index(g["symbol"]), "symbol": g["symbol"], "fractional": [float(x) for x in g["fractional"]]} if isinstance(g, dict) else int(g) for g in ghosts_opt]
    # The report states the options with the family's defaults, as the molecular route's does: an absent
    # `filter_cutoff` is the automatic filter and an absent `energy_shift` is 0.1 eV, both applied above.
    driver._basis_report = dict(confinement={}, polarization={}, diffuse={}, options=family.resolved_options(options), capped=capped, cutoff=cutoff, species=dict(zip(unique_species, datasets)))
    return request, dataset_paths
