"""Integration tests for all-electron NAO-AE XAS / XANES (molecular and periodic)."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru


def test_nao_ae_molecular_co_k_edge_xas(tmp_path):
    log_path = tmp_path / "co_xas.txt"
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.128]])
    co.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0, "relativity": "scalar"},
        scf_options={"guesses": 1},
        txt=str(log_path),
        trace=False,
    )
    co.get_potential_energy()
    energies = np.linspace(265.0, 310.0, 120)
    spec = co.calc.get_xas(
        absorbing_atom=0, core_hole="hch1s", energies=energies, broadening="gaussian", fwhm=1.0,
    )
    assert spec.element == "C"
    assert spec.core_hole == "hch1s"
    pi_star_idx = int(np.argmax(spec.sigma_x))
    assert spec.sigma_x[pi_star_idx] > 50.0 * spec.sigma_z[pi_star_idx]
    assert np.max(spec.sigma_x) > 5.0 * np.max(spec.sigma_z)
    assert np.allclose(spec.sigma_x, spec.sigma_y, rtol=1e-3, atol=1e-5)
    assert "[XAS / XANES]" in log_path.read_text()
    co.calc.close()


def test_nao_ae_periodic_si_xas(tmp_path):
    log_path = tmp_path / "si_xas.txt"
    si = bulk("Si", "diamond", a=5.43)
    si.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0, "relativity": "scalar"},
        kpts={"size": (2, 2, 2), "gamma": True},
        txt=str(log_path),
        trace=False,
    )
    si.get_potential_energy()
    energies = np.linspace(1790.0, 1870.0, 80)
    spec = si.calc.get_xas(
        absorbing_atom=0, core_hole="hch1s", energies=energies, broadening="gaussian", fwhm=1.5,
    )
    assert spec.element == "Si"
    assert spec.transitions > 0
    assert np.max(spec.sigma_iso) > 0.0
    assert "[XAS / XANES]" in log_path.read_text()
    si.calc.close()


def test_nao_ae_periodic_float32_xas_follows_float64(tmp_path):
    spectra = {}
    for precision in ("float64", "float32"):
        lih = bulk("LiH", "rocksalt", a=4.08)
        lih.calc = Mandacaru(
            method="dft",
            xc="pbe",
            basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0},
            precision=precision,
            periodic_scf_options={"tolerance": 1e-5},
            txt=str(tmp_path / f"lih_{precision}.txt"),
            trace=False,
        )
        lih.get_potential_energy()
        spectra[precision] = lih.calc.get_xas(
            absorbing_atom=0, core_hole="hch1s", energies=np.linspace(20.0, 120.0, 200),
            broadening="gaussian", fwhm=3.0,
        )
        lih.calc.close()
    double, single = spectra["float64"], spectra["float32"]
    assert single.transitions == double.transitions > 0
    assert np.max(double.sigma_iso) > 1e-6, np.max(double.sigma_iso)
    assert np.max(np.abs(single.sigma_iso - double.sigma_iso)) < 0.05 * np.max(double.sigma_iso)
