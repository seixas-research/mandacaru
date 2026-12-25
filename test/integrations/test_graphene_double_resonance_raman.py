"""Integration tests for finite-q phonon dispersion and 4th-order KHD Double-Resonance Raman
spectroscopy on monolayer graphene using NAO-AE DFT."""

from __future__ import annotations

import numpy as np
from ase import Atoms

from mandacaru import Mandacaru


def _graphene(a: float = 2.46, vacuum: float = 6.0) -> Atoms:
    cell = np.array([
        [a, 0.0, 0.0],
        [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
        [0.0, 0.0, vacuum],
    ])
    scaled = np.array([
        [1.0 / 3.0, 1.0 / 3.0, 0.5],
        [2.0 / 3.0, 2.0 / 3.0, 0.5],
    ])
    return Atoms("C2", scaled_positions=scaled, cell=cell, pbc=True)


def test_graphene_double_resonance_raman_nao_ae(tmp_path):
    log_path = tmp_path / "graphene_dr.txt"
    g = _graphene()
    g.calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0},
        kpts={"size": (2, 2, 1), "gamma": True},
        precision="float32",
        periodic_scf_options={"tolerance": 1e-4, "smearing": "fermi-dirac", "width_ha": 0.005},
        txt=str(log_path),
        trace=False,
    )
    g.get_potential_energy()

    # Fast 1x1x1 supercell test verifying end-to-end phonon dispersion, AO-EPC, and 4th-order DR Raman
    # well within the per-test wall-time budget (< 60 s).
    res = g.calc.get_double_resonance_raman(
        laser_energies_ev=[1.96, 2.54],
        supercell=(1, 1, 1),
        supercell_kmesh=(1, 1, 1),
        coarse_kmesh=(2, 2, 1),
        dense_kmesh=(8, 8, 1),
        q_mesh=(4, 4, 1),
        electronic_broadening_ev=0.12,
        raman_fwhm_cm1=35.0,
        raman_range_cm1=(1000.0, 6000.0),
        raman_points=200,
        defect_model="on_site",
        defect_strength_ev=1.0,
    )
    gamma_w = np.asarray(res["gamma_phonons_cm1"])
    # Acoustic sum rule holds at Gamma, and optical E2g doublet is well above 1000 cm^-1
    assert np.all(np.abs(gamma_w[:3]) < 1.0)
    assert np.max(gamma_w) > 1000.0
    assert len(res["spectra"]) == 2
    for sp in res["spectra"]:
        assert np.max(sp["intensity_first_order"]) > 0.0
        assert np.max(sp["intensity_defect"]) > 0.0
        assert np.max(sp["intensity_two_phonon"]) > 0.0
    assert "[DOUBLE-RESONANCE RAMAN]" in log_path.read_text()
    g.calc.close()
