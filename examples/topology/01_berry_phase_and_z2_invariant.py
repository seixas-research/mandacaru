"""Berry-phase polarization and Z2 topological invariant on periodic crystals.

1. Modern-theory Berry-phase macroscopic polarization of centrosymmetric diamond Si
   (vanishes modulo the polarization quantum).
2. Wannier charge center (Wilson-loop) flow and Z2 topological indices (nu_0; nu_1, nu_2, nu_3)
   on spin-orbit coupled bulk Bi2Te3 (strong 3D topological insulator, nu_0 = 1).
"""

from __future__ import annotations

from ase.build import bulk
from ase.spacegroup import crystal

from mandacaru import Mandacaru

# 1. Berry-phase polarization on diamond Si
si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(
    method="dft",
    xc="pbe",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (4, 4, 4), "gamma": True},
)
si.get_potential_energy()
pol = si.calc.get_polarization(kpts=(4, 4, 4))
print("1. Diamond Si Berry-phase polarization:")
print(f"   P_vector = {pol.vector.round(5)} C/m^2 | quantum = {pol.quantum}")
si.calc.close()

# 2. Z2 topological invariant via Wilson-loop Wannier charge center flow on Bi2Te3 (SOC)
bi2te3 = crystal(
    symbols=["Te", "Bi", "Te"],
    basis=[(0, 0, 0.2117), (0, 0, 0.3990), (0, 0, 0.0)],
    spacegroup=166,
    cellpar=[4.383, 4.383, 30.487, 90, 90, 120],
    primitive_cell=True,
)
bi2te3.calc = Mandacaru(
    method="dft",
    xc="pbe",
    paw_dataset="pbe-fr",
    basis={"name": "PAW-LCAO", "size": "SZP", "filter_cutoff": True},
    kpts={"size": (3, 3, 3), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.005},
    grid_spacing=0.28,
    precision="float32",
)
bi2te3.get_potential_energy()
z2 = bi2te3.calc.get_z2_invariant(kpts=(4, 4, 4))
print(f"\n2. Bi2Te3 (pbe-fr SOC) Z2 invariant: ({z2.strong}; {z2.weak[0]}, {z2.weak[1]}, {z2.weak[2]})")
bi2te3.calc.close()
