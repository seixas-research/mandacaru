"""The ``setup`` block of a crystal snapshot, and the request ``integrations/setup_block.py`` makes.

The block is written by the Rust setup next to the ``sites`` block and parsed and checked in Rust
(``periodic::description``); here is its content, read from a snapshot a one-iteration run saved (the SCF is not needed).
Needs ``MANDACARU_PAW_PATH``.
"""
import json
import os

import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru

pytestmark = pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")

BASIS = {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}


def snapshot(atoms, path, basis=BASIS, **options):
    atoms.calc = Mandacaru(method="dft", basis=basis, trace=False, save_crystal=path,
                           periodic_scf_options={"max_iterations": 1}, **options)
    try:
        atoms.get_potential_energy()
    except Exception:  # noqa: BLE001 - one iteration does not converge; the snapshot is saved before the SCF
        if not path.exists():
            raise
    return json.loads(path.read_text())


def test_the_block_describes_the_basis_the_projectors_and_the_ion_width(tmp_path):
    atoms = Atoms("LiH", cell=[6.0, 6.2, 6.4], pbc=True, positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])
    payload = snapshot(atoms, tmp_path / "lih.json", grid_spacing=0.45, symmetry=False)
    block = payload["setup"]
    assert block["version"] == 1 and block["operations"] is None
    functions = block["functions"]
    assert len(functions["atom"]) == len(functions["m"]) == len(functions["table"]) == payload["m"]
    assert set(functions["atom"]) == {0, 1}
    assert max(functions["table"]) < len(block["tables"])
    for table in block["tables"]:
        assert len(table["r"]) == len(table["values"]) >= 4
        assert all(b > a for a, b in zip(table["r"], table["r"][1:]))
    assert len(block["projectors"]) == payload["p"]
    assert all(len(row) == 4 for row in block["projectors"])
    assert block["sigma_bohr"] > 0
    # The datasets, their digests and the centers are the sites block's, not repeated here.
    assert {"centers", "datasets", "projector_basis"} <= set(payload["sites"])
    assert not {"datasets", "centers"} & set(block)


def test_a_reduced_mesh_lists_its_operations_with_their_atom_maps(tmp_path):
    atoms = bulk("Al", "fcc", a=4.05)
    payload = snapshot(atoms, tmp_path / "al.json", grid_spacing=0.45, kpts={"size": (3, 3, 3), "gamma": True},
                       smearing={"method": "fermi-dirac", "width": 0.3}, symmetry=True)
    operations = payload["setup"]["operations"]
    count = len(payload["permutations"])
    assert count == 48
    assert len(operations["rotations"]) == len(operations["translations"]) == len(operations["atom_maps"]) == count
    assert all(len(w) == 9 and all(isinstance(x, int) for x in w) for w in operations["rotations"])
    assert all(sorted(m) == [0] for m in operations["atom_maps"])


def test_the_grid_option_takes_three_node_counts_as_a_tuple_or_a_list(tmp_path):
    atoms = bulk("Al", "fcc", a=4.05)
    for counts in ((12, 12, 12), [12, 12, 12]):
        payload = snapshot(atoms, tmp_path / "grid.json", grid=counts, kpts={"size": (1, 1, 1), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.3}, symmetry=False)
        assert payload["grid"]["shape"] == [12, 12, 12]
        (tmp_path / "grid.json").unlink()
    for wrong in ((12, 12), (12, 12, 0), (12.0, 12, 12), "abc"):
        atoms.calc = Mandacaru(method="dft", basis=BASIS, trace=False, grid=wrong)
        with pytest.raises(ValueError, match="three positive integers"):
            atoms.get_potential_energy()


# --------------------------------------------------------------------------- #
# The Rust crystal basis honors the confinement options as the molecular builder does.
# --------------------------------------------------------------------------- #


def _rust_tables(tmp_path, symbol, options):
    """The radial tables (in build order) of a one-atom Rust crystal, read from its saved snapshot."""
    atoms = Atoms(symbol, cell=[9.0] * 3, pbc=True, positions=[[4.5, 4.5, 4.5]])
    path = tmp_path / f"{symbol}.json"
    payload = snapshot(atoms, path, basis=options, grid_spacing=0.45, symmetry=False,
                       kpts={"size": (1, 1, 1), "gamma": True})
    return payload["setup"]["tables"]


def test_the_options_reach_the_rust_basis(tmp_path):
    """A smaller shift and a softer wall change the crystal's tables."""
    import numpy as np
    default = _rust_tables(tmp_path, "Si", {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200})
    for change in ({"energy_shift": 0.1}, {"confinement_potential": (3.0, 0.3)}):
        changed = _rust_tables(tmp_path, "Si", {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200,
                                                 **change})
        values = [np.asarray(t["values"]) for t in default], [np.asarray(t["values"]) for t in changed]
        assert any(a.shape != b.shape or np.max(np.abs(a - b)) > 1e-3 for a, b in zip(*values)), change


def test_a_dual_projector_crystal_builds_and_its_force_is_refused_by_name(tmp_path):
    """``projector_basis="dual"`` builds the crystal in the dual basis (the snapshot says so); its
    energy equals the raw crystal's, the basis being a change of projector coordinates; the
    analytic force engine works in the raw basis and refuses the dual one, naming it."""
    energies = {}
    for basis in ("raw", "dual"):
        atoms = Atoms("LiH", cell=[6.0, 6.2, 6.4], pbc=True, positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])
        atoms.calc = Mandacaru(method="dft", basis={**BASIS, "projector_basis": basis},
                               grid_spacing=0.45, symmetry=False, trace=False,
                               save_crystal=tmp_path / f"{basis}.json",
                               smearing={"method": "fermi-dirac", "width": 0.1})
        energies[basis] = atoms.get_potential_energy()
        assert json.loads((tmp_path / f"{basis}.json").read_text())["sites"]["projector_basis"] == basis
        if basis == "dual":
            with pytest.raises(NotImplementedError, match="dual"):
                atoms.get_forces()
    assert energies["dual"] == pytest.approx(energies["raw"], abs=1e-6)


@pytest.mark.parametrize("size", ["SZ", "DZP"])
def test_the_paw_lcao_basis_defaults_are_0_02_ev_and_two_semicore_zetas(tmp_path, size):
    """Leaving ``energy_shift`` and ``semicore_zetas`` out is ``energy_shift=0.02`` (eV) and
    ``semicore_zetas=2``, for a crystal (Si, no semicore; Na, 2s2p semicore) and a molecule alike; the earlier
    default, ``energy_shift=0.1`` with ``semicore_zetas=1``, stays one explicit request away and has the
    semicore zeta fewer."""
    import numpy as np
    from mandacaru.pseudopotentials.confinement import DEFAULT_ENERGY_SHIFT, DEFAULT_SEMICORE_ZETAS
    from mandacaru.pseudopotentials.orbitals import pseudo_basis
    from mandacaru.pseudopotentials.paw import get_paw
    assert (DEFAULT_ENERGY_SHIFT, DEFAULT_SEMICORE_ZETAS) == (0.02, 2)
    base = {"name": "PAW-LCAO", "size": size, "filter_cutoff": 200}
    new = {"energy_shift": 0.02, "semicore_zetas": 2}
    old = {"energy_shift": 0.1, "semicore_zetas": 1}
    tables = {}
    for symbol in ("Si", "Na"):
        for name, extra in (("implicit", {}), ("explicit", new), ("old", old)):
            (tmp_path / symbol / name).mkdir(parents=True)
            tables[symbol, name] = _rust_tables(tmp_path / symbol / name, symbol, {**base, **extra})
        assert ([t["values"] for t in tables[symbol, "implicit"]]
                == [t["values"] for t in tables[symbol, "explicit"]]), symbol
        assert ([t["values"] for t in tables[symbol, "implicit"]]
                != [t["values"] for t in tables[symbol, "old"]]), symbol
    # Si has no semicore shell: only the confinement moves it. Na gains one table per semicore state
    # (2s, 2p); its DZP polarization shell keeps the extra orbital zeta (the decision uses the
    # reference radius, not the 0.02 eV cutoff radius), so the gain is two tables at both sizes.
    assert len(tables["Si", "implicit"]) == len(tables["Si", "old"])
    assert len(tables["Na", "implicit"]) == len(tables["Na", "old"]) + 2
    pp = {"Si": get_paw("Si", "lda-sr")}
    molecule = [pseudo_basis(["Si"], [[0.0, 0.0, 0.0]], pp, options=options)[0]
                for options in ({"size": size}, {"size": size, **new})]
    for a, b in zip(*molecule):
        np.testing.assert_array_equal(a.table.values, b.table.values)
    # and the crystal's default is the molecule's, table for table
    assert len(tables["Si", "implicit"]) == len({(f.n, f.l, f.zeta, f.polarization) for f in molecule[0]})


def _pins(atoms, calc):
    """The (filter cutoff, ion width) the crystal of ``calc`` was set up with, after one SCF step."""
    atoms.calc = calc
    try:
        atoms.get_potential_energy()
    except Exception:  # noqa: BLE001 - one iteration does not converge; the setup is done before the SCF
        pass
    return calc.periodic_problem.discretization


def _scan_calc(h):
    return Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"}, trace=False, grid_spacing=h,
                     kpts={"size": (2, 2, 2), "gamma": True}, symmetry=False,
                     smearing={"method": "fermi-dirac", "width": 0.3}, periodic_scf_options={"max_iterations": 1})


def test_a_fixed_count_scan_holds_the_basis_of_its_first_cell_and_a_new_count_does_not():
    """The automatic filter follows the grid step; at a fixed grid count the step follows the cell, so
    the basis changed along an E(V) curve (Cu, GaAs, MgO a0 0.10, 0.21, 0.07 A short at h = 0.2 A).
    One calculator holds the pins of the first cell at each count."""
    calc = _scan_calc(0.45)
    # Cells 4 % and 10 % wider than a = 4.05 A both have 7 nodes at a spacing of 0.45 A.
    first = _pins(bulk("Al", "fcc", a=4.05 * 1.04), calc)
    wide = bulk("Al", "fcc", a=4.05 * 1.10)
    assert _pins(wide, calc) == first
    fresh = _pins(wide, _scan_calc(0.45))
    assert fresh[0] < first[0] and fresh[1] > first[1], "a new calculator derives its pins from its own cell"
    # Another count is another discretization: 10 nodes.
    assert _pins(bulk("Al", "fcc", a=4.05 * 1.5), calc) != first


def _basis_block(txt):
    text = txt.read_text()
    block = text.split("[BASIS]", 1)[1].split("\n[", 1)[0]
    return dict(line.strip().split(": ", 1) for line in block.splitlines() if ": " in line)


def test_the_basis_block_states_the_filter_and_the_confinement_the_crystal_was_built_with(tmp_path):
    """A crystal basis that names neither option is filtered at the default cutoff (here capped at the Nyquist
    wave vector of its coarse grid, and the log says so) and confined at 0.02 eV; the log says so (it once read `unfiltered` and `unconfined`), and what it states is
    what the engine built: the implicit basis equals the one that names the defaults."""
    atoms = bulk("Si", "diamond", a=5.43)
    txt = tmp_path / "default.txt"
    atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"}, trace=False, txt=str(txt), grid_spacing=0.45,
                           kpts={"size": (1, 1, 1), "gamma": True}, symmetry=False,
                           smearing={"method": "fermi-dirac", "width": 0.3}, periodic_scf_options={"max_iterations": 1})
    try:
        atoms.get_potential_energy()
    except Exception:  # noqa: BLE001 - one iteration does not converge; the block is written before the SCF
        pass
    block = _basis_block(txt)
    assert block["energy_shift"] == "0.02 eV" and block["semicore_zetas"] == "2"
    assert "Bohr^-1" in block["filter_cutoff"] and block["filter_cutoff"].endswith("capped at the Nyquist cutoff of the coarser grid in use)")
    base = {"name": "PAW-LCAO", "size": "SZ"}
    for name in ("implicit", "explicit"):
        (tmp_path / name).mkdir()
    implicit = _rust_tables(tmp_path / "implicit", "Si", base)
    explicit = _rust_tables(tmp_path / "explicit", "Si", {**base, "filter_cutoff": "default", "energy_shift": 0.02, "semicore_zetas": 2})
    assert [t["values"] for t in implicit] == [t["values"] for t in explicit]


def test_the_default_filter_of_a_crystal_is_the_default_cutoff_computed_and_reported_not_the_grids_own():
    """On a grid finer than the default (0.15 A against 0.2 A) the crystal is built at the default cutoff,
    the same in a strained cell, and the log states that value: the request carries the resolved default
    (it once carried none, so the engine built the automatic filter while the log read `default`)."""
    from mandacaru.basis.filtering import DEFAULT_FILTER_SPACING_ANGSTROM, resolve_filter_cutoff
    from mandacaru.units import to_bohr

    want = resolve_filter_cutoff("default", to_bohr(DEFAULT_FILTER_SPACING_ANGSTROM))
    for scale in (1.0, 1.04):
        calc = _scan_calc(0.15)
        assert _pins(bulk("Al", "fcc", a=4.05 * scale), calc)[0] == pytest.approx(want)
        assert calc._basis_report["cutoff"] == pytest.approx(want) and not calc._basis_report["capped"]
