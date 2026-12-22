"""The default filter cutoff on the grid of a calculation (``integrations/filter_cap.py``).

Owner decision 2026-12-20: the default PAW-LCAO ``filter_cutoff`` is the Nyquist cutoff of the default grid
(0.2 A, about 940 eV), capped by the Nyquist cutoff of the grid in use, with a warning when the cap bites;
``"auto"`` stays as the explicit grid-tied filter. Needs ``MANDACARU_PAW_PATH`` for the energy test.
"""
import os
import warnings

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.basis.filtering import DEFAULT_FILTER_SPACING_ANGSTROM, cutoff_energy_ev, resolve_filter_cutoff
from types import SimpleNamespace

from mandacaru.integrations.filter_cap import crystal_filter_wavevector, stress_checked
from mandacaru.units import to_bohr


def _cubic(spacing_angstrom, count=24):
    """The lattice (columns, row-major) and the node count of a cubic cell of that grid spacing."""
    length = to_bohr(spacing_angstrom * count)
    return np.diag([length] * 3).ravel(), [count] * 3


def test_the_default_cutoff_is_the_automatic_one_at_the_default_grid_and_a_finer_grid_keeps_it():
    lattice, shape = _cubic(DEFAULT_FILTER_SPACING_ANGSTROM)
    cutoff, capped = crystal_filter_wavevector("default", lattice, shape)
    assert not capped
    assert cutoff == pytest.approx(resolve_filter_cutoff(True, to_bohr(DEFAULT_FILTER_SPACING_ANGSTROM)))
    assert cutoff_energy_ev(cutoff) == pytest.approx(940.0, abs=1.0)
    for finer in (0.15, 0.1):
        lattice, shape = _cubic(finer)
        assert crystal_filter_wavevector("default", lattice, shape) == (cutoff, False)
        automatic, _ = crystal_filter_wavevector("auto", lattice, shape)
        assert automatic is None  # the automatic filter follows the grid; the default does not


def test_the_cap_follows_a_coarser_grid_and_warns_beyond_the_rounding_of_a_node_count():
    lattice, shape = _cubic(0.21)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert crystal_filter_wavevector("default", lattice, shape) == (None, True)
    lattice, shape = _cubic(0.4)
    with pytest.warns(UserWarning, match="capped at the Nyquist cutoff of this grid"):
        assert crystal_filter_wavevector("default", lattice, shape) == (None, True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert crystal_filter_wavevector(500.0, lattice, shape) == (resolve_filter_cutoff(500.0), False)


@pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")
def test_the_default_basis_does_not_change_with_a_finer_grid_and_its_energy_difference_stays_put(tmp_path):
    """H2, two bond lengths, grids 0.2 and 0.16 A: the same cutoff, and a bond-energy difference that agrees
    within the egg-box level (the automatic filter changes the basis between these grids)."""
    cutoffs, differences = [], []
    for spacing in (0.2, 0.16):
        energies = []
        for bond in (0.74, 1.2):
            atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, bond]], cell=[7.0] * 3, pbc=False)
            atoms.center()
            atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "DZP"},
                                   grid_spacing=spacing, trace=False, txt=str(tmp_path / f"h2_{spacing}_{bond}.txt"))
            energies.append(atoms.get_potential_energy())
        cutoffs.append(atoms.calc._basis_report["cutoff"])
        differences.append(energies[1] - energies[0])
    assert cutoffs[0] == pytest.approx(cutoffs[1])
    assert differences[0] == pytest.approx(differences[1], abs=0.01)


def test_a_stress_on_a_basis_that_follows_the_grid_warns_and_one_on_a_fixed_basis_does_not():
    """fcc Cu on a 12^3 grid: the stress of the capped default (or of ``"auto"``) is wrong by a sign against the
    finite difference of the free energy, so it warns; at the fixed cutoff it matches to 0.3 %."""
    for report in ({"capped": True, "options": {"filter_cutoff": "default"}}, {"options": {"filter_cutoff": "auto"}}):
        with pytest.warns(UserWarning, match="Pulay-like term the stress omits"):
            assert stress_checked(SimpleNamespace(_basis_report=report), 1.0) == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stress_checked(SimpleNamespace(_basis_report={"capped": False, "options": {"filter_cutoff": "default"}}), 1.0)
        stress_checked(SimpleNamespace(_basis_report={"options": {"filter_cutoff": 940.0}}), 1.0)
