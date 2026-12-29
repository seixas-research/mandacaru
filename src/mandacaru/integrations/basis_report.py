"""What the ``[BASIS]`` block of a run log says.

A basis is built at run time: the size hierarchy, the confinement and the
Fourier filter are options, not files, so what the user typed is not a record of
the basis that ran. The defaults left alone (a PAW-LCAO basis is filtered and
confined), the radii an ``energy_shift`` resolved to and the dataset each
element was read from are decided below the calculator. This module gathers
them into the two things a log block is made of, keyed ``fields`` and named
``tables``; it formats what the builder and the native integrals already hold
and computes nothing.

The PAW-LCAO recipe leaves what it resolved on ``driver._basis_report``
(:func:`mandacaru.integrations.paw_molecular.build`); an all-electron basis is
reported from the specification the native engine received.
"""

import os
from collections import Counter

from .. import _native
from ..units import from_hartree, to_angstrom

#: The ``source`` of a dataset generated in the session rather than read.
IN_MEMORY = "generated-in-memory"


def _option_text(value):
    if isinstance(value, dict):
        ordered = sorted(value.items())
        return "{" + ", ".join(f"{k}: {_option_text(v)}" for k, v in ordered) + "}"
    return str(value)


def _functions(driver, symbols):
    """``basis_functions``, ``s_min`` and the ``functions`` table, from the native report."""
    report = _native.integrals_report(driver.integrals)
    per_atom = Counter(report["atom_of_orbital"])
    rows = [("symbol", "atoms", "functions_per_atom")]
    rows += [(s, symbols.count(s), per_atom[symbols.index(s)]) for s in dict.fromkeys(symbols)]
    return report["n_orbitals"], f"{report['overlap_min']:.3e}", rows


def _zeta_text(options):
    from ..models.radial import resolve_split_scheme

    split_norm, tail_norms = resolve_split_scheme(options.get("zeta_split"))
    if tail_norms is not None:
        return ("first_zeta: tail norms " + ", ".join(f"{t:g}" for t in tail_norms)
                + " (norm of the tail, every zeta split from the first)")
    return (f"last_zeta: split norm {split_norm:g} (squared norm of the tail, each "
            "zeta split from the previous one, halved per zeta)")


def _confinement_fields(family, options, confined, fields):
    from ..pseudopotentials.confinement import (
        energy_shift_label, resolve_polarization_method, validate_confinement_potential)

    method = resolve_polarization_method(options.get("polarization_method"),
                                         options.get("energy_shift"))
    fields["polarization_method"] = (
        "orbital (r^k R_{l-1}(r) on the first empty channel, one shell per added l)" if method == "orbital" else
        "gaussian (quasi-Gaussian: r^l [exp(-r^2/r_char^2) - (a - b r^2)], further shells split "
        "from it; the polarization_shells table marks the elements that add one zeta r R_outer(r))")
    # The label reads "energy_shift 0.1 eV"; the key already says so.
    fields.update(energy_shift=energy_shift_label(options.get("energy_shift")).removeprefix("energy_shift "), semicore_zetas=_option_text(options.get("semicore_zetas")))  # elements without semicore shells ignore the latter
    if confined:
        amplitude, inner = validate_confinement_potential(options.get("confinement_potential"))
        fields["confinement_potential"] = (
            f"A exp(-(r_c - r_i)/(r - r_i)) / (r_c - r), A = {amplitude:g} Ha, "
            f"r_i = {inner:g} r_c")


def _dataset_fields(driver, species, fields):
    """The functional and the folder the datasets were read from."""
    functionals = sorted({str(getattr(species[s], "xc", "lda")).upper() for s in species})
    # The one-center terms differ by method (guide/pseudopotentials.md).
    terms = ("the dataset's frozen one-center Hartree and exchange-correlation terms" if driver.method == "dft"
             else "the exact one-center Coulomb tensor and the frozen core's exchange")
    # A meta-GGA the datasets were not generated with re-evaluates their exchange-correlation
    # spheres itself (the engine's `meta_sphere`): the log says whose terms ran.
    meta = next((f["name"] for f in _native.functional_table()
                 if f["name"] == getattr(driver, "xc", None) and f["meta"]), None)
    if driver.method == "dft" and meta is not None:
        terms = (f"the dataset's frozen one-center Hartree terms; the one-center "
                 f"exchange-correlation is evaluated for {meta}")
    fields["dataset_xc"] = f"{', '.join(functionals)} (atomic reference; {terms})"
    sources = [str(getattr(species[s], "source", IN_MEMORY)) for s in species]
    folders = list(dict.fromkeys(os.path.dirname(source) for source in sources
                                 if source != IN_MEMORY))
    fields["paw_dataset"] = ("; ".join(f"{os.path.basename(folder)} ({folder})"
                                       for folder in folders)
                             if folders else f"none ({IN_MEMORY})")


def _dataset_row(symbol, pp):
    r_cut = max(float(c.r_cut) for c in pp.channels.values())
    return (symbol, int(round(float(getattr(pp, "atomic_number", 0) or 0))),
            f"{float(pp.valence_charge):g}", max(pp.channels), f"{r_cut:.4f}",
            os.path.basename(str(getattr(pp, "source", IN_MEMORY))).replace(" ", "_"),
            getattr(pp, "content_sha256", None) or "none")


def _orbital_rows(symbol, pp, report):
    """One row per basis state, and only per basis state.

    A semicore channel has two states; a dataset channel that holds no state (the 2p of H, Li
    and Be) is not a basis function and has no row. The zetas of a state and the polarization
    shells are those the engine built (``_native.paw_basis`` shells), not a restatement of the
    recipe: the polarization count sits on the row of the valence state the shells are built from,
    the ``base_l`` the engine reports for a Gaussian shell, the valence ``l`` below the first
    ``r^k`` shell for those (the outermost one when none is below).
    """
    from ..pseudopotentials.confinement import free_energy
    from ..pseudopotentials.orbitals import basis_states

    confined = report["confinement"]
    shells = report["shells"][symbol]
    polarization = [shell.l for shell in shells if shell.polarization]
    zetas = Counter((shell.n, shell.l) for shell in shells
                    if not shell.polarization and not shell.diffuse)
    states = basis_states(pp, precision := report["precision"])
    valence = [state for state in states if not state.semicore]
    # The r^k shells sit on the valence channel below their first l.
    base_l = gaussian.base_l if (gaussian := report["polarization"].get(symbol)) else max(
        filter([*polarization, 9][0].__gt__, (state.l for state in valence)))
    base = max((state for state in valence if state.l == base_l), key=lambda state: state.index)
    table = []
    for state in states:
        orbital = confined.get(symbol, {}).get((int(state.l), int(state.index)))
        count = len(polarization) if state is base else 0
        if orbital is None:
            free = from_hartree(float(free_energy(pp, state.l, state.index, precision)), "eV")
            cells = ("unconfined", "unconfined", f"{free:.6f}", f"{free:.6f}", "0.000000")
        else:
            cells = (f"{orbital.r_c:.4f}", f"{to_angstrom(orbital.r_c):.4f}",
                     f"{from_hartree(float(orbital.free_energy), 'eV'):.6f}",
                     f"{from_hartree(float(orbital.energy), 'eV'):.6f}",
                     f"{orbital.achieved_shift:.6f}")
        table.append((symbol, state.n, state.l, zetas.get((state.n, state.l), 0), count) + cells)
    return table


def _tables(species, options, report, symbols):
    """The ``datasets``, ``orbitals`` and ``polarization_shells`` tables."""
    datasets = [("symbol", "Z", "Z_ion", "l_max", "r_cut_Bohr", "source", "content_sha256")]
    orbitals = [("symbol", "n", "l", "zetas", "polarization", "r_c_Bohr", "r_c_Angstrom",
                 "eps_free_eV", "eps_basis_eV", "shift_eV")]
    for symbol, pp in species.items():
        datasets.append(_dataset_row(symbol, pp))
        orbitals.extend(_orbital_rows(symbol, pp, report))
    tables = {"datasets": datasets, "orbitals": orbitals}
    if report["polarization"]:
        tables["polarization_shells"] = [
            ("symbol", "l", "based_on_l", "r_cut_Bohr", "r_char_Bohr", "r_c_at_0.3eV_Bohr", "orbital_zeta")
        ] + [(symbol, shell.l, shell.base_l, f"{shell.r_cut:.4f}", f"{shell.r_char:.4f}",
              f"{shell.reference_radius:.4f}", f"{shell.orbital_zeta}")
             for symbol, shell in report["polarization"].items()]
    if report.get("diffuse"):
        from ..pseudopotentials.diffuse import shells_table
        tables["diffuse_shells"] = shells_table(report["diffuse"])
    if report.get("diffuse_box"):
        from ..pseudopotentials.diffuse import box_table
        tables["diffuse_box"] = box_table(report["diffuse_box"], symbols)
    return tables


def _paw(driver, symbols, fields):
    from ..basis.filtering import cutoff_energy_ev, filter_label
    from ..models.radial import DEFAULT_NAO_SIZE
    from ..pseudopotentials.families import lookup_family

    report = driver._basis_report
    options, species = report["options"], report["species"]
    basis = driver._periodic_basis if driver.integrals is None else driver.basis
    family = lookup_family(basis if isinstance(basis, str) else basis["name"])
    fields["family"] = f"{family.label} ({family.description})"
    fields["size"] = _option_text(options.get("size", DEFAULT_NAO_SIZE))
    fields["zeta_split"] = _zeta_text(options)
    if "projector_basis" in family.options:
        fields["projector_basis"] = options.get("projector_basis", "raw")
    if "energy_shift" in family.options:
        _confinement_fields(family, options, report["confinement"], fields)
    if "diffuse" in family.options:
        from ..pseudopotentials.diffuse import diffuse_recipe_text
        fields["diffuse"] = diffuse_recipe_text(options.get("diffuse"))
    cutoff = report["cutoff"]
    fields["filter_cutoff"] = "unfiltered" if cutoff is None else f"{cutoff:.4f} Bohr^-1 ({cutoff_energy_ev(cutoff):.2f} eV), " + filter_label(options.get("filter_cutoff"), report.get("capped", False))
    fields["local_potential"] = "range-separated: long range on the grid, short range on atom-centered quadrature"
    _dataset_fields(driver, species, fields)
    if "shells" in report:
        return _tables(species, options, report, symbols)
    return {"datasets": [("element", "Z", "valence_e", "l_max", "r_cut_bohr", "file", "sha256"), *(_dataset_row(s, species[s]) for s in dict.fromkeys(symbols))]}


def basis_report(driver, geometry):
    """``(fields, tables)`` of the ``[BASIS]`` block.

    A calculation without a geometry built no basis, so only the storage
    precision of its state is stated. Each table is a list of rows whose first
    row is the column names; cells never contain spaces.
    """
    from ase.data import chemical_symbols

    fields, tables = {}, {}
    has_nao_ae_spec = driver._basis_spec is not None and driver._basis_spec.get("name") == "NAO-AE"
    if geometry is not None and (driver.integrals is not None or driver._basis_report is not None or has_nao_ae_spec):
        symbols = [chemical_symbols[z] for z in geometry.numbers]
        spec = driver._basis_spec
        basis = driver._periodic_basis if (driver.integrals is None and not has_nao_ae_spec) else driver.basis
        name = basis if isinstance(basis, str) else basis.get("name", "per_element")
        fields["name"] = "per-element" if name == "per_element" else str(name)
        supercell = driver.capabilities.quantum and any(geometry.pbc)
        if spec is None and not supercell:
            tables.update(_paw(driver, symbols, fields))
        elif spec is not None:
            fields["family"] = "all-electron"
            if options := {key: value for key, value in spec.items() if key != "name"}:
                fields["options"] = _option_text(options)
        if supercell and driver.integrals is not None:
            cells = _native.bloch_supercell(driver.integrals)
            fields["supercell"] = f"{' x '.join(str(n) for n in cells['mesh'])} (primitive cells: {cells['n_cells']}; basis_functions and s_min are the supercell's, functions are per primitive cell)"
        elif supercell and has_nao_ae_spec:
            fields["supercell"] = f"{' x '.join(str(n) for n in driver._kpts_spec['size'])} (primitive cells: {driver.n_supercells})"
        if driver.integrals is not None:
            fields["basis_functions"], fields["s_min"], rows = _functions(driver, symbols)
            tables["functions"] = rows
    # The one owner of the storage precision: no other block repeats it.
    fields["precision"] = driver._precision
    return fields, tables

