"""1H-MoS2 monolayer: G0W0 with Spin-Orbit Coupling (SOC).

Uses fully relativistic PAW potentials (library='pbe-fr', relativistic='spin-orbit')
on a 3x3x1 Gamma-centered mesh (which includes the K = (1/3, 2/3, 0) valley)
and compares the KS and G0W0 direct gaps as well as the valence-band spin-orbit
splitting Delta_SO at K.
"""

import math
from ase import Atoms
from mandacaru import Mandacaru, _native

a = 3.16  # Angstrom
c = 8.50  # vacuum thickness (Angstrom)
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
periodic = mos2.calc.result.periodic

gw = _native.Session.crystal_g0w0(
    periodic,
    cutoff=1.5,
    bands=(4, 4),
    symmetry=True,
)
print(
    f"1H-MoS2 SOC G0W0: KS direct gap = {gw['ks_direct_gap']:.3f} eV -> "
    f"QP direct gap = {gw['qp_direct_gap']:.3f} eV"
)
print(
    f"  IBZ k={gw['ibz_kpoints']}/{gw['full_kpoints']}, "
    f"IBZ q={gw['ibz_qpoints']}/{gw['full_kpoints']}, wall={gw['wall_time_s']:.2f}s"
)
print("\n" + gw["txt"])
