"""Water: the Kohn-Sham kinetic energy density and the electron localization function as .cube files."""
import os
from ase.build import molecule
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

atoms = molecule("H2O")
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "DZP"}, grid_spacing=0.2)
atoms.get_potential_energy()

tau = atoms.get_kinetic_energy_density()
elf = atoms.get_elf()
# On PAW-LCAO the density and tau are those of the smooth valence orbitals (the one-center charge is
# reported apart as augmentation_charge), so the integral of tau is the kinetic energy of the smooth
# orbitals, not an all-electron value; an all-electron basis ("NAO-AE") shows the oxygen 1s cusp here
# only as finely as grid_spacing resolves it.
density = atoms.calc.volumetric_field("density")
field = atoms.calc.volumetric_field("kinetic_energy_density")
print(f"Grid {tau.shape}: the integral of tau is {field.integral:.6f} Ha; the smooth density holds "
      f"{density.integral:.6f} electrons and the PAW augmentation {density.augmentation_charge:.6f} more")
print(f"ELF lies in [{elf.min():.3f}, {elf.max():.3f}]; it is zero below 1e-8 e/Bohr^3")

atoms.calc.write_cube(os.path.join(DATA, "h2o_elf.cube"), quantity="elf")
atoms.calc.write_cube(os.path.join(DATA, "h2o_kinetic_energy_density.cube"), quantity="kinetic_energy_density")
