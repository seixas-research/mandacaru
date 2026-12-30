"""Interaction energy of the He dimer with and without the counterpoise correction.

A ghost atom carries its element's basis functions and grid but no nucleus and no electrons, so a
monomer can borrow its partner's functions (``NAO`` only). Mark ghosts with the per-atom array
``"ghost"``. All structures keep the atoms of the dimer in place, so they share one grid. The
uncorrected difference uses the bare monomer; the corrected one the monomer with the ghost
partner, which removes the basis-set superposition error. A small basis and grid: the numbers
show the procedure and are not converged, and the semilocal functional has no dispersion.
"""
import numpy as np
from ase import Atoms
from mandacaru import Mandacaru

POSITIONS = [[3.0, 3.0, 3.0], [3.0, 3.0, 5.6]]


def energy(symbols, positions, ghost=None):
    atoms = Atoms(symbols, positions=positions, cell=[6.0, 6.0, 8.6])
    if ghost is not None:
        atoms.set_array("ghost", np.array(ghost))
    atoms.calc = Mandacaru(method="dft", xc="pbe",
                           basis={"name": "NAO", "size": "DZP", "integration_level": 1})
    return atoms.get_potential_energy()


dimer = energy("He2", POSITIONS)
bare = energy("He", POSITIONS[:1]) + energy("He", POSITIONS[1:])
counterpoise = (energy("He2", POSITIONS, ghost=[False, True])
                + energy("He2", POSITIONS, ghost=[True, False]))

print(f"E(AB) = {dimer:.6f} eV")
print(f"interaction energy, bare monomers: {(dimer - bare) * 1000:.3f} meV")
print(f"interaction energy, counterpoise:  {(dimer - counterpoise) * 1000:.3f} meV")
print(f"basis-set superposition error:     {(bare - counterpoise) * 1000:.3f} meV")
