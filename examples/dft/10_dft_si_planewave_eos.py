"""Equation of state of diamond silicon in a plane-wave basis, saved as a PNG.

The Kohn-Sham orbitals are plane waves up to ``cutoff_energy`` (eV) and the PAW
datasets are those of the PAW-LCAO library. The pressure of every cell comes from
the analytic stress, so it is a second check of the minimum the energy gives.
"""
import os
import matplotlib.pyplot as plt
import numpy as np
from ase.build import bulk
from ase.eos import EquationOfState
from ase.units import GPa
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

lattice_constants = np.linspace(5.30, 5.56, 6)
volumes, energies, pressures = [], [], []
for a in lattice_constants:
    atoms = bulk("Si", "diamond", a=a)
    atoms.calc = Mandacaru(method="dft",
                           xc="pbe",
                           basis={"name": "planewave", "cutoff_energy": 500.0},
                           kpts={"size": (4, 4, 4), "gamma": True},
                           smearing={"method": "fermi-dirac", "width": 0.1})
    energies.append(atoms.get_potential_energy())
    pressures.append(-atoms.get_stress(voigt=True)[:3].mean() / GPa)
    volumes.append(atoms.get_volume())
    print(f"a = {a:.3f} A   E = {energies[-1]:.5f} eV   p = {pressures[-1]:7.3f} GPa")

eos = EquationOfState(volumes, energies, eos="birchmurnaghan")
v0, e0, bulk_modulus = eos.fit()
a0 = (4.0 * v0) ** (1.0 / 3.0)
print(f"a0 = {a0:.3f} A   B = {bulk_modulus / GPa:.1f} GPa")

fig, (ax_energy, ax_pressure) = plt.subplots(1, 2, figsize=(9, 3.5))
ax_energy.plot(lattice_constants, energies, "o")
ax_energy.axvline(a0, color="gray", linestyle=":")
ax_energy.set_xlabel("a (A)")
ax_energy.set_ylabel("E (eV)")
ax_pressure.plot(lattice_constants, pressures, "o")
ax_pressure.axhline(0.0, color="gray", linestyle=":")
ax_pressure.set_xlabel("a (A)")
ax_pressure.set_ylabel("pressure (GPa)")
fig.tight_layout()
fig.savefig(os.path.join(DATA, "si_planewave_eos.png"), dpi=150)
