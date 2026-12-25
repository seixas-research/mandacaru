"""Regression tests for the ASE input, output.txt logging, and architecture audit fixes."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru
from mandacaru.basis import relativity
from mandacaru.integrations.ase import ASECalculator, atoms_from_geometry
from mandacaru.integrations.berry import _positive_step
from mandacaru.structure import geometry_value


def _h2(d: float = 0.74) -> Atoms:
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, d]])
    mol.center(vacuum=3.5)
    return mol


def test_atoms_from_geometry_with_ghost_atoms_does_not_crash():
    atoms = _h2()
    atoms.set_array("ghost", np.array([False, True], dtype=bool))
    geom = geometry_value(atoms)
    rebuilt = atoms_from_geometry(geom)
    assert list(rebuilt.arrays["ghost"]) == [False, True]


def test_uhf_magnetic_moment_does_not_raise_keyerror():
    mol = _h2()
    mol.calc = Mandacaru(
        method="uhf",
        charge=1,
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        trace=False,
    )
    mag = mol.get_magnetic_moment()
    assert mag == pytest.approx(1.0, abs=1e-6)
    mol.calc.close()


def test_charged_molecule_in_electric_field_preserves_net_force():
    mol = _h2()
    mol.calc = Mandacaru(
        method="dft",
        xc="lda",
        charge=1,
        electric_field=np.array([0.0, 0.0, 0.5]),
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        trace=False,
    )
    forces = mol.get_forces()
    assert forces[:, 2].sum() == pytest.approx(0.5, abs=1e-2)
    mol.calc.close()


def test_sawtooth_center_zero_is_preserved_and_set_keeps_attached_atoms():
    mol = _h2()
    calc = Mandacaru(
        method="dft",
        xc="lda",
        sawtooth_center=0.0,
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        trace=False,
    )
    assert calc._electric_field_options.get("sawtooth_center") == 0.0
    mol.calc = calc
    calc.set(xc="pbe")
    assert calc._attached_atoms is mol
    assert "atoms" not in calc._constructor_options
    assert isinstance(calc.todict(), dict) and calc.todict()["xc"] == "pbe"
    calc.close()

    ase_calc = ASECalculator(method="dft", xc="lda", trace=False)
    ase_calc.set(xc="pbe")
    assert ase_calc.calculation.xc == "pbe"
    ase_calc.close()


def test_relativity_mass_factor_and_berry_positive_step_and_validate_fit():
    r = np.linspace(0.05, 5.0, 40)
    v = -1.0 / r
    m, mp, mpp = relativity.mass_factor(r, v, -0.5, atomic_number=1.0)
    assert m.shape == r.shape and mp.shape == r.shape and mpp.shape == r.shape

    for bad in (0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            _positive_step(bad, "displacement")

    with pytest.raises(ValueError, match="exact exchange|ri-v"):
        Mandacaru(method="dft", xc="pbe+ts", basis="NAO-AE", two_body="ri-v", trace=False)


def test_nao_ae_crystal_refuses_paw_only_eels_with_not_implemented():
    si = bulk("Si", "diamond", a=5.43)
    si.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        kpts={"size": (1, 1, 1), "gamma": True},
        trace=False,
    )
    si.get_potential_energy()
    with pytest.raises(NotImplementedError):
        si.calc.get_eels_spectrum([0.1, 0.0, 0.0])
    si.calc.close()


def test_output_txt_deleted_file_resets_step_and_logs_compute_device(tmp_path):
    log_path = tmp_path / "output.txt"
    mol = _h2()
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 1},
        grid_spacing=0.6,
        txt=str(log_path),
        trace=False,
    )
    mol.calc = calc
    mol.get_potential_energy()
    text1 = log_path.read_text()
    assert "compute_device:" in text1
    assert ("GPU (" in text1) or ("CPU (" in text1)
    assert "[PERFORMANCE]" in text1

    # Deleting output.txt must start a fresh file at step 1 (not leaked step 2).
    log_path.unlink()
    mol.positions[1, 2] += 0.02
    mol.get_potential_energy()
    text2 = log_path.read_text()
    assert "step: 1" in text2
    assert "geometry step 2" not in text2
    calc.close()
