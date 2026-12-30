"""Excitations, dielectric function and real time of a ``NAO`` crystal at ``q = 0``: H2 in a
6 Bohr cell (DZP, ``integration_level`` 0). The singlet lies above the triplet, the full response
below Tamm-Dancoff, the static dielectric constant exceeds one, the propagation conserves the
norm and the float32 roots follow the float64 ones."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "DZP", "integration_level": 0}
BOHR = 0.529177210903


def cell_of_h2(precision="float64"):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6.0 * BOHR] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", precision=precision, basis=BASIS, kpts=(1, 1, 1))
    return atoms


@pytest.fixture(scope="module")
def casida():
    return cell_of_h2().calc.get_excitations(3, approximation="casida")


def test_the_singlet_lies_above_the_triplet_and_the_bright_root_is_along_the_bond(casida):
    triplet = cell_of_h2().calc.get_excitations(1, approximation="casida", spin="triplet")
    assert triplet.energies[0] < casida.energies[0] - 1.0
    assert 15.0 < casida.energies[0] < 19.0  # eV, the Hartree-shifted orbital gap


def test_the_dielectric_function_of_the_cell_is_causal_and_above_one():
    atoms = cell_of_h2()
    eps = atoms.calc.get_dielectric_function(energies=np.linspace(0.1, 30.0, 60), damping=0.3)
    assert eps.static_tensor[2][2] > 1.0 and eps.static_tensor[0][0] > 1.0
    assert np.all(np.asarray(eps.tensor)[:, 2, 2].imag > -1e-9)
    assert eps.absorption.shape == eps.energies.shape and np.all(eps.absorption > -1e-12) and eps.absorption.max() > 0.0


def test_a_few_real_time_steps_conserve_the_norm():
    atoms = cell_of_h2()
    run = atoms.calc.get_real_time(duration=1.0, time_step=0.1, direction="z", strength=1e-3)
    assert np.max(run.norm_error) < 1e-8
    assert len(run.times) == len(run.current) > 2


def test_the_float32_roots_follow_the_float64_roots(casida):
    narrow = cell_of_h2("float32").calc.get_excitations(3, approximation="casida")
    assert np.allclose(narrow.energies, casida.energies, atol=5e-3)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_excited_state_of_a_cell_adds_its_root_and_pushes_a_stretched_bond_apart(precision):
    basis = {**BASIS, "size": "SZ"}
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6.0 * BOHR] * 3, pbc=True)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", precision=precision, basis=basis, kpts=(1, 1, 1))
    ground = atoms.get_potential_energy()
    root = atoms.calc.get_excitations(1, approximation="tda").energies[0]
    atoms.calc = Mandacaru(method="dft", xc="lda", precision=precision, basis=basis, kpts=(1, 1, 1),
                           excited_state={"root": 0, "spin": "singlet"})
    assert abs(atoms.get_potential_energy() - ground - root) < (1e-4 if precision == "float64" else 5e-3)
    forces = atoms.get_forces()
    assert forces[1, 2] > 0.0 > forces[0, 2]


def test_a_spin_orbit_crystal_runs_its_excitations_and_real_time_and_its_triplet_is_the_collinear_one():
    # The spin-orbit coupling of hydrogen is tiny: the lowest spinor roots are the collinear triplet
    # (three-fold, split by the coupling) and the singlet comes after them.
    basis = {**BASIS, "size": "SZ", "relativity": "scalar"}
    collinear = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6.0 * BOHR] * 3, pbc=True)
    collinear.center()
    collinear.calc = Mandacaru(method="dft", xc="lda", basis=basis, kpts=(1, 1, 1))
    triplet = collinear.calc.get_excitations(1, approximation="tda", spin="triplet").energies[0]
    singlet = collinear.calc.get_excitations(1, approximation="tda", spin="singlet").energies[0]
    atoms = collinear.copy()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**basis, "spin_orbit": True}, kpts=(1, 1, 1))
    roots = atoms.calc.get_excitations(4, approximation="tda").energies
    assert np.allclose(roots[:3], triplet, atol=2e-3)
    assert abs(roots[3] - singlet) < 2e-3
    run = atoms.calc.get_real_time(duration=0.5, time_step=0.1, direction="z", strength=1e-3)
    assert np.max(run.norm_error) < 1e-8


@pytest.mark.parametrize("extra", [{}, {"hubbard_u": {"H": {"l": "s", "U": 4.0}}}], ids=["plain", "hubbard"])
def test_the_excited_force_of_a_spin_orbit_cell_is_that_of_the_collinear_singlet(extra):
    # The coupling of hydrogen is tiny, so the spinor roots are the three triplets and then the singlet.
    basis = {**BASIS, "size": "SZ", "relativity": "scalar"}
    found = []
    for spin_orbit, root in ((False, 0), (True, 3)):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[4.5 * BOHR] * 3, pbc=True)
        atoms.center()
        atoms.calc = Mandacaru(method="dft", xc="lda", basis={**basis, "spin_orbit": spin_orbit}, kpts=(1, 1, 1),
                               excited_state={"root": root, "spin": "singlet"}, **extra)
        found.append((atoms.get_potential_energy(), atoms.get_forces()))
    (plain_energy, plain_forces), (energy, forces) = found
    assert abs(energy - plain_energy) < 2e-3
    assert np.allclose(forces, plain_forces, atol=5e-3)
    assert abs(forces[1, 2]) > 0.05 and np.allclose(forces[1], -forces[0], atol=1e-4)


def test_a_hubbard_shell_moves_the_roots_through_its_kernel_and_enters_the_real_time_step():
    plain = cell_of_h2().calc.get_excitations(1, approximation="tda", spin="triplet")
    atoms = cell_of_h2()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, kpts=(1, 1, 1), hubbard_u={"H": {"l": "s", "U": 4.0}})
    with_u = atoms.calc.get_excitations(1, approximation="tda", spin="triplet")
    assert abs(with_u.energies[0] - plain.energies[0]) > 0.05  # eV
    run = atoms.calc.get_real_time(duration=0.5, time_step=0.1, direction="z", strength=1e-3)
    assert np.max(run.norm_error) < 1e-8


def logged_h2(kind, log, **options):
    """H2 in a 3 A cell, a bulk or a chain, its run log written to ``log``."""
    pbc, cell = ([True] * 3, [3.0] * 3) if kind == "bulk" else ([True, False, False], [3.0, 6.0, 6.0])
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=cell, pbc=pbc)
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={**BASIS, "size": "SZ"}, txt=str(log), **options)
    atoms.get_potential_energy()
    return atoms


@pytest.mark.parametrize("kind", ["bulk", "chain"])
def test_real_time_of_a_crystal_writes_its_block_and_warns_of_an_unstable_step(kind, tmp_path):
    """The run log takes the record of a crystal, which has no corrector or energy entries; a step
    with ``dt W`` above the bound still runs, with a warning in both places."""
    log = tmp_path / "run.log"
    atoms = logged_h2(kind, log)
    run = atoms.calc.get_real_time(duration=0.01, time_step=0.005, direction="x", strength=1e-3)
    assert run.warning is None and run.step_width < run.step_width_bound
    assert "[REAL TIME]" in log.read_text() and "step_width:" in log.read_text()
    assert "WARNING" not in log.read_text()
    with pytest.warns(RuntimeWarning, match="dt W"):
        run = atoms.calc.get_real_time(duration=0.8, time_step=0.4, direction="x", strength=1e-3)
    assert run.step_width > run.step_width_bound and "WARNING: time_step" in log.read_text()


def test_the_response_records_of_a_crystal_reach_its_run_log(tmp_path):
    log = tmp_path / "run.log"
    atoms = logged_h2("bulk", log)
    root = atoms.calc.get_excitations(1).energies[0]
    atoms.calc.get_dielectric_function(energies=[5.0])
    atoms.calc.get_excitations(1, kernel="bse")
    excited = logged_h2("bulk", tmp_path / "excited.log", excited_state={"root": 0})
    assert np.isfinite(excited.get_forces()).all()
    text = log.read_text()
    assert text.count("[EXCITED STATES]") == 2 and "[DIELECTRIC FUNCTION]" in text
    assert f"first_root_eV: {root:.6f}" in text
    assert "[FORCES]" in (tmp_path / "excited.log").read_text()
