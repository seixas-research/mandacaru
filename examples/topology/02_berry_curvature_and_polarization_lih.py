"""Polarization, Berry phase, curvature, Chern number and Hall conductivity of a polar LiH crystal.

LiH in a skew cell has no inversion, so a nonzero polarization, and is time-reversal symmetric,
so it has no Hall response: the Chern number and the conductivity vanish. The Berry mesh is
passed with ``kpts=`` and is independent of the SCF mesh. ``smearing`` is narrow on purpose,
since the polarization and the curvature refuse a fractionally occupied state. A coarse grid and
a single-zeta basis: not a converged LiH. See ``docs/source/guide/berry.md``.
"""
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

bohr = 0.529177210903
cell = np.array([[7.0, 0.0, 0.0], [0.8, 6.5, 0.0], [0.4, 0.6, 7.5]]) * bohr
lih = Atoms("LiH", scaled_positions=[[0.1, 0.2, 0.15], [0.1 + 3.0 / 7.0, 0.2, 0.15]],
            cell=cell, pbc=True)
lih.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                     grid_spacing=0.4 * bohr, kpts={"size": (2, 1, 1), "gamma": True},
                     smearing={"method": "fermi-dirac", "width": 0.01})

mesh = (4, 2, 2)
p = lih.calc.get_polarization(kpts=mesh)
print("polarization (C/m^2):", p.vector.round(4), "quanta:", p.fractional.round(4))
phase = lih.calc.get_berry_phase(0, kpts=mesh)
print("Berry phase along G_1 (rad):", np.round(phase.phase, 4), "spread:", np.round(phase.phase_spread, 4))
plane = lih.calc.get_berry_curvature(2, kpts=(4, 4, 1))
print("Chern number:", plane.chern_number, "largest plaquette flux (rad):", round(float(plane.max_flux), 4))
print("Hall conductivity (S/cm):", lih.calc.get_anomalous_hall_conductivity(kpts=(3, 3, 3)))
