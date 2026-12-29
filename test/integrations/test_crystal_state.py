"""``Mandacaru(save_state=...)`` and ``Mandacaru(load_state=...)``: the converged state of a
crystal's SCF as a file. A calculator that loads it does not run the SCF, and every reader of a
converged crystal (the energy, the band structure, the density of states, the quasiparticle gap)
gives the numbers of the run that wrote it. The container (checksum, manifest, format version) and
the identity are gated in ``crates/mandacaru-core/tests/periodic/periodic_state.rs``; here the
calculator hands the paths across and refuses what the file cannot serve.

Bulk Si on a PAW-LCAO SZ basis, 2x2x2 Gamma-centered mesh (needs ``MANDACARU_PAW_PATH``).
"""

import numpy as np
import pytest
from ase.build import bulk

from mandacaru import Mandacaru


def silicon(**options):
    atoms = bulk("Si", "diamond", a=5.43)
    settings = dict(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                    kpts={"size": (2, 2, 2), "gamma": True})
    settings.update(options)
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    path = tmp_path_factory.mktemp("state") / "si.state"
    atoms = silicon(save_state=str(path))
    atoms.get_potential_energy()
    return atoms, path


@pytest.fixture(scope="module")
def loaded(written):
    atoms, path = written
    again = silicon(load_state=str(path))
    again.get_potential_energy()
    return again


def test_the_loaded_state_has_the_energy_of_the_run_that_wrote_it(written, loaded):
    atoms, path = written
    assert path.stat().st_size > 0
    assert loaded.get_potential_energy() == atoms.get_potential_energy()
    assert loaded.calc.result.periodic is not None


def test_the_loaded_bands_and_density_of_states_are_the_live_ones(written, loaded):
    atoms = written[0]
    live = atoms.calc.band_structure("GXLG", npoints=11).energies
    again = loaded.calc.band_structure("GXLG", npoints=11).energies
    assert np.array_equal(live, again)
    live_dos = atoms.calc.dos(width=0.2, npoints=101)
    again_dos = loaded.calc.dos(width=0.2, npoints=101)
    assert np.array_equal(np.asarray(live_dos[1]), np.asarray(again_dos[1]))


def test_the_loaded_state_gives_the_live_quasiparticle_gap(written, loaded):
    live = written[0].calc.get_gw(cutoff=1.8, bands=(4, 4))
    again = loaded.calc.get_gw(cutoff=1.8, bands=(4, 4))
    assert again.qp_direct_gap == live.qp_direct_gap
    assert again.qp_indirect_gap == live.qp_indirect_gap
    assert np.array_equal(again.qp_eigenvalues, live.qp_eigenvalues)


def test_an_edited_file_is_refused_by_its_checksum(written, tmp_path):
    path = written[1]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    edited = tmp_path / "edited.state"
    edited.write_bytes(bytes(data))
    atoms = silicon(load_state=str(edited))
    with pytest.raises(ValueError, match="SHA-256"):
        atoms.get_potential_energy()


def test_a_file_of_another_calculation_is_refused_by_name(written):
    path = written[1]
    other = silicon(load_state=str(path), smearing=("gaussian", 0.2))
    with pytest.raises(ValueError, match="another calculation"):
        other.get_potential_energy()
    bigger = silicon(load_state=str(path), kpts={"size": (3, 3, 3), "gamma": True})
    with pytest.raises(ValueError, match="another calculation"):
        bigger.get_potential_energy()


def test_a_missing_file_is_named(tmp_path):
    atoms = silicon(load_state=str(tmp_path / "absent.state"))
    with pytest.raises(ValueError, match="cannot open"):
        atoms.get_potential_energy()


def test_the_two_directions_and_the_other_methods_are_refused(tmp_path):
    path = str(tmp_path / "s.state")
    with pytest.raises(ValueError, match="one"):
        silicon(save_state=path, load_state=path)
    with pytest.raises(ValueError, match="load_state"):
        silicon(load_state=path, checkpoint=str(tmp_path / "c"), resume=str(tmp_path / "c"))
    with pytest.raises(ValueError, match="save_state"):
        Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"}, save_state=path)


def test_a_float32_state_is_smaller_and_gives_back_its_energy(tmp_path):
    narrow, wide = tmp_path / "f32.state", tmp_path / "f64.state"
    single = silicon(precision="float32", save_state=str(narrow))
    energy = single.get_potential_energy()
    silicon(save_state=str(wide)).get_potential_energy()
    assert narrow.stat().st_size < wide.stat().st_size
    again = silicon(precision="float32", load_state=str(narrow))
    assert again.get_potential_energy() == energy
