"""The ``Excitations`` view: native broadening, natural transition orbitals and units.

H2 on a PAW-LCAO DZP basis; needs ``MANDACARU_PAW_PATH``."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils import parse_output


@pytest.fixture(scope="module")
def excitations():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "DZP"},
                           grid_spacing=0.3)
    return atoms.calc.get_excitations(4, approximation="casida")


def test_the_spectrum_has_the_total_oscillator_strength(excitations):
    axis = np.linspace(0, 80, 40001)
    for shape in ("gaussian", "lorentzian"):
        spectrum = excitations.spectrum(axis, width=0.2, shape=shape)
        area = np.trapezoid(spectrum, axis)
        assert abs(area - excitations.oscillator_strengths.sum()) < 0.02 * excitations.oscillator_strengths.sum()
    with pytest.raises(ValueError, match="lorentzian"):
        excitations.spectrum(axis, shape="voigt")


def test_natural_transition_orbitals_are_weighted_pairs(excitations):
    weights, occupied, empty = excitations.natural_transition_orbitals(0)
    assert abs(weights.sum() - 1) < 1e-12 and np.all(np.diff(weights) <= 1e-15)
    assert occupied.shape == empty.shape
    assert excitations.nto_weights(0)[0] == pytest.approx(weights[0])
    density = excitations.transition_density_matrix(0)
    assert np.allclose(density, density.T)


def test_roots_carry_the_irrep_of_their_excitation(tmp_path):
    """H2 in NAO-AE SZ has two orbitals, sigma_g and sigma_u: one transition, of odd parity. The label is
    the native one, once per root, and the operator is not applied by irrep (one irrep holds the
    only transition: nothing to take apart); the run log's ``[EXCITED STATES]`` block carries the
    same label and the one summary line."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5])
    atoms.center()
    atoms.calc = Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "SZ"}, txt=str(tmp_path / "run.log"))
    found = atoms.calc.get_excitations(1)
    assert len(found.irreps) == len(found) and found.irreps[0].endswith("u")
    assert "not blocked" in found.irrep_blocking
    # The native counts: the same five in the view and in the one `operator_work` line of the log.
    assert set(found.work) == {
        "pair_products", "grid_lanes", "grid_passes", "poisson_solves", "xc_evaluations"}
    assert all(isinstance(count, int) and count >= 0 for count in found.work.values())
    block = parse_output(str(tmp_path / "run.log"))["excited_states"]
    assert block["irreps"] == found.irrep_blocking
    assert f"pair_products {found.work['pair_products']};" in block["operator_work"]
    assert [root["irrep"] for root in block["roots"]] == found.irreps


def test_transitions_name_reference_orbitals(excitations):
    first = excitations.transitions(0)[0]
    assert first.spin is None
    assert first.occupied < excitations.occupied[0] <= first.empty and 0 < first.weight <= 1 + 1e-12
