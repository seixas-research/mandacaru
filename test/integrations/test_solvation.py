"""``CalculationResult.solvation`` and the solvent-aware dielectric function: the implicit-solvent
terms of a crystal's SCF as the user sees them. The physics (the hydration free energy of water,
the optical modes, the bulk potential plateau) is gated in
``crates/mandacaru-core/tests/periodic_response/periodic_solvation.rs``; here the calculator hands
``solvent=`` across and the view comes back in the user's units.

Hydrogen fluoride in a box on a PAW-LCAO SZ basis, Gamma only (needs ``MANDACARU_PAW_PATH``).
"""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

HARTREE_EV = 27.211386245988


def molecule(**options):
    atoms = Atoms("HF", positions=[[0, 0, 0], [0, 0, 0.92]], cell=[6.0, 6.0, 6.0], pbc=True)
    atoms.center()
    settings = dict(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                    kpts={"size": (1, 1, 1), "gamma": True}, grid_spacing=0.4, symmetry=False)
    settings.update(options)
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def solvated():
    atoms = molecule(solvent="water")
    atoms.get_potential_energy()
    return atoms


def test_a_vacuum_run_has_no_solvation_terms():
    atoms = molecule()
    atoms.get_potential_energy()
    assert atoms.calc.result.solvation is None


def test_the_total_is_the_electrostatic_plus_the_cavity_term(solvated):
    s = solvated.calc.result.solvation
    assert s.solvent == "water" and s.energy_unit == "eV"
    assert s.total == pytest.approx(s.electrostatic + s.cavitation + s.ionic, abs=1e-9)
    assert s.electrostatic < 0 < s.surface_area
    assert s.eps_static > s.eps_optical > 1.0
    # The last solve took conjugate-gradient iterations (193 measured on this molecule) and met
    # its tolerance.
    assert 0 < s.gpe_iterations < 1000 and s.residual < 1e-3
    assert s.txt.strip()


def test_atomic_units_are_the_same_numbers_in_hartree(solvated):
    ev = solvated.calc.result.solvation
    ha = molecule(solvent="water", atomic_units=True)
    ha.get_potential_energy()
    s = ha.calc.result.solvation
    assert s.energy_unit == "Ha"
    assert s.total * HARTREE_EV == pytest.approx(ev.total, abs=1e-6)


def test_a_solvent_the_engine_does_not_know_is_refused():
    atoms = molecule(solvent="not-a-solvent")
    with pytest.raises(ValueError, match="solvent"):
        atoms.get_potential_energy()


def test_the_optical_mode_reaches_the_dielectric_function(solvated):
    energies = np.linspace(0.5, 8.0, 16)
    vacuum = solvated.calc.get_dielectric_function(energies, solvent_optical_mode="gs_only")
    assert vacuum is not None
    with pytest.raises(ValueError, match="gs_only"):
        solvated.calc.get_dielectric_function(energies, solvent_optical_mode="nope")


def test_a_saved_state_belongs_to_the_environment_it_was_solved_in(tmp_path):
    vacuum, water = tmp_path / "vacuum.state", tmp_path / "water.state"
    molecule(save_state=str(vacuum)).get_potential_energy()
    molecule(solvent="water", save_state=str(water)).get_potential_energy()
    # The same atoms, mesh and options in another environment are another calculation, whichever
    # way the file was written.
    with pytest.raises(Exception, match="another calculation"):
        molecule(solvent="water", load_state=str(vacuum)).get_potential_energy()
    with pytest.raises(Exception, match="another calculation"):
        molecule(load_state=str(water)).get_potential_energy()
    # The same environment reads it back, solvation terms included.
    live = molecule(solvent="water")
    live.get_potential_energy()
    again = molecule(solvent="water", load_state=str(water))
    assert again.get_potential_energy() == live.get_potential_energy()
    assert again.calc.result.solvation.total == live.calc.result.solvation.total


def test_a_crystal_whose_state_the_file_cannot_carry_is_refused_before_the_scf(tmp_path):
    # An external field and DFT+U are refused at once: the SCF the file would follow is not run.
    path = tmp_path / "field.state"
    for options in ({"electric_field": [0.0, 0.0, 0.5]}, {"hubbard_u": {"F": {"l": "p", "U": 2.0}}}):
        atoms = molecule(save_state=str(path), **options)
        with pytest.raises(NotImplementedError, match="converged state"):
            atoms.get_potential_energy()
        assert atoms.calc.result is None or not path.exists()
        assert not path.exists()
