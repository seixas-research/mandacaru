"""Finite-q phonons and double-resonance Raman of a dimerized hydrogen chain (NAO-AE DFT),
displaced along the bond: the first-order line sits on the stretch mode and the two-phonon line
on its overtone, in float64 and in float32; the phonons of the two precisions agree."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

FWHM = 35.0


def _chain(precision, log_path, period, vacuum, kmesh, **basis):
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
                  cell=[period, vacuum, vacuum], pbc=True)
    atoms.calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO-AE", "size": "SZ", "integration_level": 0, **basis},
        kpts={"size": (kmesh, 1, 1), "gamma": True},
        precision=precision,
        periodic_scf_options={"tolerance": 1e-4, "smearing": "fermi-dirac", "width_ha": 0.005},
        txt=str(log_path),
        trace=False,
    )
    atoms.get_potential_energy()
    return atoms.calc


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_double_resonance_raman_nao_ae_lines_follow_the_stretch_mode(precision, tmp_path):
    log_path = tmp_path / "raman.txt"
    calc = _chain(precision, log_path, period=2.4, vacuum=8.0, kmesh=2)
    result = calc.get_double_resonance_raman(
        laser_energies_ev=[2.54],
        supercell=(1, 1, 1),
        supercell_kmesh=(1, 1, 1),
        coarse_kmesh=(2, 1, 1),
        dense_kmesh=(4, 1, 1),
        q_mesh=(2, 1, 1),
        electronic_broadening_ev=0.12,
        raman_fwhm_cm1=FWHM,
        raman_range_cm1=(1000.0, 10000.0),
        raman_points=600,
        defect_model="on_site",
        defect_strength_ev=1.0,
        displacement_directions=[0],
    )
    calc.close()
    frequencies = result["gamma_phonons_cm1"]
    spectrum, = result["spectra"]
    assert frequencies.dtype == spectrum["intensity_total"].dtype == np.dtype(precision)
    # Displaced along the bond only: the four transverse modes are not computed (zero), and of
    # the two modes along the bond the translation vanishes (acoustic sum rule), leaving the
    # stretch.
    assert np.count_nonzero(np.abs(frequencies) < 1.0) == frequencies.size - 1 == 5
    stretch = np.max(frequencies)
    assert 3000.0 < stretch < 4500.0
    shift = spectrum["raman_shift_cm1"]
    assert abs(shift[np.argmax(spectrum["intensity_first_order"])] - stretch) < FWHM
    assert abs(shift[np.argmax(spectrum["intensity_two_phonon"])] - 2.0 * stretch) < FWHM
    for name in ("intensity_first_order", "intensity_two_phonon", "intensity_defect"):
        assert np.max(spectrum[name]) > 0.0
    assert "[DOUBLE-RESONANCE RAMAN]" in log_path.read_text()


def test_double_resonance_raman_nao_ae_float32_phonons_follow_float64(tmp_path):
    # The Gamma modes from linear response: the same quantity in far fewer solves than the
    # displaced cells of the spectrum.
    modes = {}
    for precision in ("float64", "float32"):
        calc = _chain(precision, tmp_path / f"{precision}.txt", period=3.6, vacuum=5.0, kmesh=1,
                      tail_norm=0.01)
        phonons = calc.get_dfpt_phonons(q_mesh=(1, 1, 1), compute_vdos=False,
                                        temperatures_k=(300.0,))
        calc.close()
        assert phonons.dispersion_cm1.dtype == np.dtype(precision)
        modes[precision] = np.asarray(phonons.modes_at()["frequencies_cm1"])
    stretch = np.max(modes["float64"])
    assert 3000.0 < stretch < 4500.0
    assert abs(np.max(modes["float32"]) - stretch) < 0.01 * stretch
