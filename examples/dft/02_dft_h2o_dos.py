"""Density of states of H2O from its Kohn-Sham eigenvalues, saved as a PNG."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.build import molecule
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

atoms = molecule("H2O")
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(
    method="dft",
    xc="lda",
    basis={"name": "PAW-LCAO", "size": "DZP"},
    grid_spacing=0.2,
)
atoms.get_potential_energy()

energy, dos = atoms.calc.dos(width=0.3, npoints=2000)
fermi = atoms.calc.get_fermi_level()
print(f"Fermi/HOMO reference: {fermi:.3f} eV")

fig, ax = plt.subplots()
ax.plot(energy, dos)
ax.axvline(fermi, color="gray", ls="--")
ax.set_xlabel("Energy (eV)")
ax.set_ylabel("DOS (states/eV)")
fig.savefig(os.path.join(DATA, "h2o_dos.png"), dpi=150)
plt.close(fig)
