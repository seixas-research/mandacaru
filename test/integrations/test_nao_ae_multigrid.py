"""The integration levels and the multigrid SCF of the ``NAO-AE`` basis: the cascadic and V-cycle
modes change the path of the SCF and not its converged answer, on molecules (closed shell, smeared
open shell, spinor) and crystals, and the energy approaches the finest level from level 0 to 2."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru

MODES = ("cascadic", "vcycle")


def basis(level=1, **extra):
    return {"name": "NAO-AE", "size": "SZ", "integration_level": level, **extra}


def water():
    atoms = molecule("H2O")
    atoms.positions[1] += (0.0, 0.05, 0.03)
    atoms.center(vacuum=4.0)
    return atoms


def run(atoms, forces=True, **options):
    atoms.calc = Mandacaru(method=options.pop("method", "dft"), trace=False, **options)
    energy = atoms.get_potential_energy()
    result = (energy, atoms.calc.results.get("free_energy", energy), atoms.get_forces() if forces else None)
    atoms.calc.close()
    return result


def assert_same(found, reference):
    assert found[0] == pytest.approx(reference[0], abs=1e-6)  # eV
    assert found[1] == pytest.approx(reference[1], abs=1e-6)
    if reference[2] is not None:
        np.testing.assert_allclose(found[2], reference[2], atol=1e-4)  # eV/A


def test_every_multigrid_mode_converges_to_the_single_level_molecule():
    options = dict(xc="pbe", basis=basis())
    reference = run(water(), scf_options={"multigrid_scf": "off"}, **options)
    for mode in MODES:
        assert_same(run(water(), scf_options={"multigrid_scf": mode}, **options), reference)


def test_every_multigrid_mode_gives_the_free_energy_of_a_smeared_open_shell():
    """O2 restricted, smeared: the two electrons of the degenerate pair carry an entropy term."""

    def oxygen():
        atoms = molecule("O2")
        atoms.set_initial_magnetic_moments([0.0, 0.0])
        atoms.center(vacuum=4.0)
        return atoms

    options = dict(xc="pbe", basis=basis(), smearing={"method": "fermi-dirac", "width": 0.2}, forces=False)
    reference = run(oxygen(), scf_options={"multigrid_scf": "off"}, **options)
    assert reference[1] < reference[0] - 0.1  # -width * S
    for mode in MODES:
        assert_same(run(oxygen(), scf_options={"multigrid_scf": mode}, **options), reference)


def test_every_multigrid_mode_converges_to_the_single_level_spinor_molecule():
    def hydrogen_bromide():
        atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.5]])
        atoms.center(vacuum=4.0)
        return atoms

    options = dict(xc="lda", basis=basis(relativity="scalar", spin_orbit=True), forces=False)
    reference = run(hydrogen_bromide(), scf_options={"multigrid_scf": "off"}, **options)
    for mode in MODES:
        assert_same(run(hydrogen_bromide(), scf_options={"multigrid_scf": mode}, **options), reference)


def hydrogen_chain(vacuum=6.0):
    return Atoms("H2", positions=[[0, 0, 0], [0.9, 0, 0]], cell=[2.0, vacuum, vacuum], pbc=True)


def test_every_multigrid_mode_converges_to_the_single_level_crystal():
    options = dict(xc="lda", basis=basis(), kpts=(2, 1, 1))
    reference = run(hydrogen_chain(), periodic_scf_options={"multigrid_scf": "off"}, **options)
    for mode in MODES:
        found = run(hydrogen_chain(), periodic_scf_options={"multigrid_scf": mode}, **options)
        assert_same(found, reference)


def test_hartree_fock_runs_single_level_and_the_log_says_why(tmp_path):
    reference = run(dihydrogen(), method="rhf", basis=basis(), forces=False)
    log = tmp_path / "rhf.txt"
    found = run(dihydrogen(), method="rhf", basis=basis(), scf_options={"multigrid_scf": "vcycle"}, txt=str(log), forces=False)
    assert_same(found, reference)
    assert "vcycle not run" in log.read_text()


def dihydrogen():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0.05, 0]])
    atoms.center(vacuum=3.0)
    return atoms


OTHER_ROUTES = [{"xc": "pbe0"}, {"xc": "lda", "solvent": "water"}, {"xc": "lda", "hubbard_u": {"H": {"l": "s", "U": 3.0}}},
                {"xc": "pbe0", "basis": basis(relativity="scalar", spin_orbit=True), "forces": False}]
ROUTE_IDS = ["hybrid", "solvent", "hubbard", "spinor-hybrid"]


@pytest.mark.parametrize("route", OTHER_ROUTES, ids=ROUTE_IDS)
def test_every_multigrid_mode_runs_the_other_molecular_routes(route, tmp_path):
    route = {"basis": basis(), **route}
    reference = run(dihydrogen(), scf_options={"multigrid_scf": "off"}, **route)
    for mode in MODES:
        log = tmp_path / f"{mode}.txt"
        found = run(dihydrogen(), scf_options={"multigrid_scf": mode}, txt=str(log), **route)
        assert_same(found, reference)
        assert "level-0 Fock builds" in log.read_text()


CRYSTAL_ROUTES = [
    {"xc": "pbe0", "basis": basis()},
    {"xc": "lda", "basis": basis(), "solvent": "water"},
    {"xc": "lda", "basis": basis(relativity="scalar", spin_orbit=True)},
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", CRYSTAL_ROUTES, ids=["hybrid", "solvent", "spinor"])
def test_every_multigrid_mode_runs_the_other_crystal_routes(route, mode, tmp_path):
    # A narrow cell: the solvent reaction field is solved on a mesh that fills the vacuum.
    options = dict(kpts=(1, 1, 1), forces=False, **route)
    reference = run(hydrogen_chain(4.0), periodic_scf_options={"multigrid_scf": "off"}, **options)
    log = tmp_path / "scf.txt"
    found = run(hydrogen_chain(4.0), periodic_scf_options={"multigrid_scf": mode}, txt=str(log), **options)
    assert_same(found, reference)
    assert "level-0 Fock builds" in log.read_text()


def test_the_energy_approaches_the_fine_level_along_the_ladder():
    energies = [run(water(), xc="pbe", basis=basis(level), forces=False)[0] for level in (0, 1, 2)]
    assert abs(energies[1] - energies[2]) < abs(energies[0] - energies[2])
    assert abs(energies[1] - energies[2]) < 0.05 * len(water())  # eV
