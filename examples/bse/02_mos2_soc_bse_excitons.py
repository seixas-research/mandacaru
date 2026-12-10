"""1H-MoS2 monolayer: BSE excitons with Spin-Orbit Coupling (SOC).

Uses fully relativistic PAW potentials (pbe-fr, spin-orbit) on a 3x3x1 mesh
and solves the spinor BSE Hamiltonian to resolve dark and bright spin-orbit-split
excitons (including the characteristic A and B excitonic transitions).
"""

import math
from ase import Atoms
from mandacaru import Mandacaru

a = 3.16
c = 8.50
dz = 1.564 / c
mos2 = Atoms(
    symbols=["Mo", "S", "S"],
    cell=[
        [a, 0.0, 0.0],
        [0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
        [0.0, 0.0, c],
    ],
    scaled_positions=[
        [1.0 / 3.0, 1.0 / 3.0, 0.5],
        [2.0 / 3.0, 2.0 / 3.0, 0.5 - dz],
        [2.0 / 3.0, 2.0 / 3.0, 0.5 + dz],
    ],
    pbc=[True, True, True],
)

mos2.calc = Mandacaru(
    method="dft",
    xc="pbe",
    paw_dataset="pbe-fr",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    kpts={"size": (3, 3, 1), "gamma": True},
    smearing={"method": "fermi-dirac", "width": 0.01},
)
mos2.get_potential_energy()

excitons = mos2.calc.get_excitations(
    num_states=8,
    approximation="tda",
    spin="singlet",
    kernel="bse",
    bands=(4, 4),
    cutoff=1.5,
    symmetry=True,
)
print("=== 1H-MoS2 SOC BSE Excitons ===")
print(excitons.txt)
