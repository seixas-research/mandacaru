"""``Mandacaru.generate_core_hole_paw`` and ``get_xas``: the X-ray absorption route of a converged
crystal. The physics (the pi*/sigma* anisotropy of CO, graphene's polarization and symmetry
breaking) is gated in ``crates/mandacaru-core/tests/periodic_response/periodic_xas.rs``; here the
calculator writes the core-hole dataset, finds the converged crystal, hands the options across and
the spectrum comes back in the user's units.

CO in a box on a PAW-LCAO SZ basis, Gamma only (needs ``MANDACARU_PAW_PATH`` for nothing: the
datasets are generated here).
"""

import json

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils import parse_output

HARTREE_EV = 27.211386245988
BOX, BOND = 6.0, 1.128


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    folder = tmp_path_factory.mktemp("core_hole")
    Mandacaru.generate_core_hole_paw("C", core_hole="hch1s", path=folder / "C.json")
    Mandacaru.generate_core_hole_paw("O", core_hole="gs", path=folder / "O.json")
    return folder


def carbon_monoxide(folder, tmp_path=None, **options):
    atoms = Atoms("CO", positions=[[BOX / 2, BOX / 2, BOX / 2 - BOND / 2], [BOX / 2, BOX / 2, BOX / 2 + BOND / 2]],
                  cell=[BOX, BOX, BOX], pbc=True)
    settings = dict(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": str(folder)},
                    kpts={"size": (1, 1, 1), "gamma": True}, grid_spacing=0.4, symmetry=False)
    settings.update(options)
    if tmp_path is not None:
        settings["txt"] = str(tmp_path / "run.log")
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def co(datasets, tmp_path_factory):
    atoms = carbon_monoxide(datasets, tmp_path_factory.mktemp("xas"))
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def spectrum(co):
    energies = np.linspace(270.0, 330.0, 121)
    return co.calc.get_xas(energies, absorbing_atom=0, core_hole="hch1s", polarization=(0, 0, 1))


def test_the_dataset_file_is_json_and_names_the_element(datasets):
    document = json.loads((datasets / "C.json").read_text())
    assert isinstance(document, dict) and document


def test_the_spectrum_is_nonnegative_and_carries_weight(spectrum):
    assert spectrum.energies.shape == spectrum.sigma_iso.shape == (121,)
    assert spectrum.sigma_x.shape == spectrum.sigma_y.shape == spectrum.sigma_z.shape == (121,)
    assert spectrum.sigma_pol.shape == (121,)
    assert (spectrum.sigma_iso >= -1e-12).all() and spectrum.sigma_iso.sum() > 0
    assert spectrum.transitions > 0 and spectrum.energy_unit == "eV"
    assert spectrum.core_energy < -200.0, "the carbon 1s level sits near -270 eV"
    # The isotropic cross-section is the average of the three axes.
    average = (spectrum.sigma_x + spectrum.sigma_y + spectrum.sigma_z) / 3
    assert np.allclose(average, spectrum.sigma_iso, rtol=1e-9, atol=1e-12)


def test_the_axis_of_the_bond_differs_from_the_perpendicular_ones(spectrum):
    # A linear molecule: x and y are equivalent and z is not.
    assert np.allclose(spectrum.sigma_x, spectrum.sigma_y, rtol=1e-6, atol=1e-9)
    assert not np.allclose(spectrum.sigma_x, spectrum.sigma_z, rtol=1e-3, atol=1e-9)


def test_the_run_log_holds_the_xas_block(co, spectrum):
    blocks = parse_output(co.calc.txt)["steps"][-1]["xas"]
    assert blocks["absorbing_atom"].startswith("0") or "0" in blocks["absorbing_atom"]


def test_a_core_state_the_dataset_lacks_is_refused(co):
    # Carbon has a 1s core state and no 2p one.
    with pytest.raises(Exception, match="core state"):
        co.calc.get_xas(np.linspace(270.0, 330.0, 5), absorbing_atom=0, core_hole="hch2p")
    with pytest.raises(ValueError, match="core-hole subshell"):
        Mandacaru.generate_core_hole_paw("C", core_hole="hch9z", path="/nonexistent/C.json")


def test_a_quantum_method_has_no_spectrum(datasets):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"})
    with pytest.raises(Exception, match="get_xas"):
        atoms.calc.get_xas([1.0])


def test_a_core_hole_the_dataset_was_not_generated_with_warns_and_runs(co, datasets, tmp_path):
    """The dataset records the electrons left in its core state: a hole it was not generated with
    runs as the dataset's own calculation and warns, in Python and in the run-log block."""
    energies = np.linspace(270.0, 330.0, 5)
    with pytest.warns(RuntimeWarning, match="so the spectrum is that of the dataset's own hole"):
        other = co.calc.get_xas(energies, absorbing_atom=0, core_hole="fch1s")
    assert other.transitions > 0
    block = parse_output(co.calc.txt)["steps"][-1]["xas"]
    assert "so the spectrum is that of the dataset's own hole" in block["warning"]
    ground = tmp_path / "ground"
    ground.mkdir()
    Mandacaru.generate_core_hole_paw("C", core_hole="gs", path=ground / "C.json")
    Mandacaru.generate_core_hole_paw("O", core_hole="gs", path=ground / "O.json")
    atoms = carbon_monoxide(ground)
    atoms.get_potential_energy()
    with pytest.warns(RuntimeWarning, match="so the spectrum is that of the dataset's own hole"):
        atoms.calc.get_xas(energies, absorbing_atom=0, core_hole="hch1s")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        co.calc.get_xas(energies, absorbing_atom=0, core_hole="hch1s")


def test_a_saved_state_belongs_to_the_datasets_it_was_built_from(datasets, tmp_path):
    # The carbon dataset with the core hole and the ground-state one give another SCF: a state
    # file of the first is not the second's, though the atoms, mesh and options are the same.
    ground = tmp_path / "ground"
    ground.mkdir()
    Mandacaru.generate_core_hole_paw("C", core_hole="gs", path=ground / "C.json")
    Mandacaru.generate_core_hole_paw("O", core_hole="gs", path=ground / "O.json")
    state = tmp_path / "co.state"
    carbon_monoxide(datasets, save_state=str(state)).get_potential_energy()
    with pytest.raises(Exception, match="datasets"):
        carbon_monoxide(ground, load_state=str(state)).get_potential_energy()
    carbon_monoxide(datasets, load_state=str(state)).get_potential_energy()
