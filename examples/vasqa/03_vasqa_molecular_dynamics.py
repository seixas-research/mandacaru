"""H2 velocity Verlet with VASQA forces, on a frozen architecture.

The first geometry searches its ansatz from the empty sequence.  Every later
geometry has ``transfer_steps=0``: the previous ansatz keeps its operators and
only its angles are relaxed at the new positions, so the energy is one smooth
branch along the trajectory and the total energy is conserved up to the
integrator's own error: the printed drift and excursion are the check.  (A
measurement on this small system, 40 steps from a 0.80 A bond, gave a bounded
oscillation of 5.79 meV and no jump; see the VASQA tutorial.)  ``result.transfer["architecture_changed"]``
says, at each step, whether the canonical architecture differs from the carried one
(a refused or unkept transfer counts as a change); a frozen run counts none.  A geometry that
refuses the carried ansatz runs a full ``max_steps`` search, so ``max_steps`` is kept modest.
"""
import os
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)

atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.90]])
atoms.center(vacuum=3.0)
atoms.calc = Mandacaru(method="vasqa",
                       basis={"name": "PAW-LCAO", "size": "SZ"},
                       grid_spacing=0.25,
                       pool="qeb",
                       max_steps=30,          # the first geometry, from empty
                       transfer=True,
                       transfer_steps=0,      # every later geometry: angles only
                       seed=1234,
                       txt=os.path.join(DATA, "h2_md.log"))

dynamics = VelocityVerlet(atoms, timestep=0.5 * units.fs,
                          trajectory=os.path.join(DATA, "h2_md.traj"))
first = atoms.get_total_energy()
energies, switches = [first], 0
print(f"t =  0.0 fs  d = {atoms.get_distance(0, 1):.4f} A  E_total = {first:.5f} eV")
for step in range(20):
    dynamics.run(1)
    energies.append(atoms.get_total_energy())
    changed = atoms.calc.result.transfer["architecture_changed"]
    switches += changed
    print(f"t = {0.5 * (step + 1):4.1f} fs  d = {atoms.get_distance(0, 1):.4f} A  "
          f"E_total = {energies[-1]:.5f} eV  architecture changed: {changed}")

print(f"energy drift (last - first): {energies[-1] - energies[0]:+.6f} eV")
print(f"largest excursion: {max(energies) - min(energies):.6f} eV")
print(f"architecture switches: {switches}")
