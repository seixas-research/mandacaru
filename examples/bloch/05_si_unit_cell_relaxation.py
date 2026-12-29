"""Silicon diamond unit cell relaxation with ADAPT-VQE and PAW-LCAO.

Relaxes the periodic unit cell (minimizing Voigt stress and forces) using
ADAPT-VQE on the supercell, PAW-LCAO in the full valence space (16 qubits <= 18 qubits),
matrix-free Cholesky decomposition, and ASE's ExpCellFilter with BFGS.

It shows the first steps of a cell relaxation, not an equilibrium lattice constant:
the Gamma point of the two-atom cell alone samples silicon so poorly that this
model's energy keeps falling as the cell grows past the experimental 5.43 Angstrom.
The optimizer steps are kept short: a full BFGS step leaves the range where the
mean-field reference of the supercell converges.
"""
from ase.build import bulk
from ase.filters import ExpCellFilter
from ase.optimize import BFGS
import numpy as np
from mandacaru import Mandacaru

# 1. Silicon diamond structure (2 atoms in primitive cell)
# Initial lattice parameter a = 5.50 Angstrom
si = bulk("Si", "diamond", a=5.50)
initial_volume = si.get_volume()
print(f"Initial lattice parameter: a = 5.5000 Angstrom | Volume = {initial_volume:.4f} Angstrom^3")

# 2. Attach ADAPT-VQE calculator (a crystal: the Born-von Karman supercell) with PAW-LCAO and Cholesky
# Full valence space has 8 spatial orbitals = 16 qubits (<= 18 qubits).
calc = Mandacaru(
    method="adapt-vqe",
    crystal_orbitals="real-space",
    basis={"name": "PAW-LCAO", "size": "SZ"},
    two_body="cholesky",
    kpts=(1, 1, 1),
    max_iterations=2,
)
si.calc = calc

# Initial forces and stress
forces0 = si.get_forces()
stress0 = si.get_stress(voigt=True)
print(f"Initial max force: {np.max(np.abs(forces0)):.4e} eV/Angstrom")
print("Initial Voigt stress (xx, yy, zz, yz, xz, xy):")
print(f"  {stress0.round(4)} eV/Angstrom^3")

# 3. Unit cell relaxation minimizing forces and stress
# ExpCellFilter with hydrostatic_strain=True preserves diamond cubic symmetry.
ucf = ExpCellFilter(si, hydrostatic_strain=True)
dyn = BFGS(ucf, logfile="-", maxstep=0.02)  # about 2 % of the lattice constant per step

print("\nStarting unit cell optimization with BFGS + ExpCellFilter...")
dyn.run(fmax=0.05, steps=3)

final_volume = si.get_volume()
final_forces = si.get_forces()
final_stress = si.get_stress(voigt=True)

print("\n--- Relaxation Summary ---")
print(f"Initial Volume: {initial_volume:.4f} Angstrom^3 -> Final Volume: {final_volume:.4f} Angstrom^3")
print(f"Final max force: {np.max(np.abs(final_forces)):.4e} eV/Angstrom")
print("Final Voigt stress:")
print(f"  {final_stress.round(4)} eV/Angstrom^3")
print("Three relaxation steps completed (not a converged equilibrium).")
