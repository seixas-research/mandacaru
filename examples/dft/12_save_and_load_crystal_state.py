"""Save the converged state of a crystal and read it in a later run without an SCF.

``save_state`` writes the density, potentials, eigenvalues and eigenvectors of the finished SCF;
``load_state`` reads them for the same geometry, basis, functional, precision and ``kpts``, so
densities of states, bands and the other readers of a converged crystal work from the file.
Silicon on a 2 x 2 x 2 mesh with a minimal basis (not converged). The file goes to ``data/``.
"""
import os

from ase.build import bulk
from mandacaru import Mandacaru

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
STATE = os.path.join(DATA, "si_state.mnd")

OPTIONS = dict(method="dft", xc="lda", basis={"name": "NAO", "size": "SZ", "integration_level": 0},
               kpts={"size": (2, 2, 2), "gamma": True})

si = bulk("Si", "diamond", a=5.43)
si.calc = Mandacaru(save_state=STATE, **OPTIONS)
print(f"SCF run:     E = {si.get_potential_energy():.6f} eV/cell")

again = bulk("Si", "diamond", a=5.43)
again.calc = Mandacaru(load_state=STATE, **OPTIONS)
print(f"loaded run:  E = {again.get_potential_energy():.6f} eV/cell")
print(f"state file:  {os.path.getsize(STATE)} bytes")
