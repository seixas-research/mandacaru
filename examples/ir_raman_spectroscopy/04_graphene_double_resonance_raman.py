"""Double-Resonance (DR) Raman Spectroscopy of Monolayer Graphene using NAO-AE DFT.

Computes the finite-q supercell phonon dispersion, real-space atomic-orbital
electron-phonon coupling (AO-EPC) with exact moving-basis Pulay corrections,
and 4th-order Kramers-Heisenberg-Dirac (KHD) Double-Resonance Raman spectra
across excitation laser energies (1.96 eV, 2.33 eV, 2.54 eV):

  - First-order resonant G band (non-dispersive)
  - Defect-assisted one-phonon DR D / D' bands (dispersive)
  - Two-phonon DR 2D (G') band (dispersive)
"""

from __future__ import annotations

import os
import numpy as np
from ase import Atoms

from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

a, vacuum = 2.46, 12.0
graphene = Atoms(
    "C2",
    scaled_positions=[[1.0 / 3.0, 1.0 / 3.0, 0.5], [2.0 / 3.0, 2.0 / 3.0, 0.5]],
    cell=[[a, 0.0, 0.0], [0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, vacuum]],
    pbc=True,
)
graphene.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "NAO-AE", "size": "DZP", "integration_level": 0},
    kpts={"size": (6, 6, 1), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.136},
    periodic_scf_options={"tolerance": 1e-6},
    txt=os.path.join(DATA, "graphene_dr_raman.txt"),
)

energy = graphene.get_potential_energy()
print(f"Graphene primitive cell energy: {energy:.6f} eV")

dr = graphene.calc.get_double_resonance_raman(
    laser_energies_ev=[1.96, 2.33, 2.54],
    supercell=(2, 2, 1),
    supercell_kmesh=(1, 1, 1),
    coarse_kmesh=(6, 6, 1),
    dense_kmesh=(24, 24, 1),
    q_mesh=(12, 12, 1),
    electronic_broadening_ev=0.10,
    raman_fwhm_cm1=30.0,
    raman_range_cm1=(1000.0, 3400.0),
    raman_points=600,
    defect_model="on_site",
    defect_strength_ev=1.0,
)

print("\n" + dr["txt"])
print("Peak positions vs laser energy (cm^-1):")
for sp in dr["spectra"]:
    shift = np.asarray(sp["raman_shift_cm1"])
    i1 = np.asarray(sp["intensity_first_order"])
    id_ = np.asarray(sp["intensity_defect"])
    i2 = np.asarray(sp["intensity_two_phonon"])
    g_mask = (shift >= 1400.0) & (shift <= 2100.0)
    d_mask = (shift >= 1150.0) & (shift <= 1900.0)
    d2_mask = (shift >= 2300.0) & (shift <= 3300.0)
    g_peak = shift[g_mask][int(np.argmax(i1[g_mask]))] if np.any(i1[g_mask] > 0) else 0.0
    d_peak = shift[d_mask][int(np.argmax(id_[d_mask]))] if np.any(id_[d_mask] > 0) else 0.0
    d2_peak = shift[d2_mask][int(np.argmax(i2[d2_mask]))] if np.any(i2[d2_mask] > 0) else 0.0
    print(
        f"  E_L = {sp['laser_energy_ev']:.2f} eV: "
        f"G = {g_peak:.1f} cm^-1 | D = {d_peak:.1f} cm^-1 | 2D = {d2_peak:.1f} cm^-1"
    )

graphene.calc.close()
