"""An excited state of a NAO crystal: energy and analytic forces of H2 in a periodic box.

A crystal takes ``excited_state=`` as a molecule does, on the all-electron basis: the energy is
that of the ground state plus the excitation energy of the root, and the forces are its analytic
gradient. Gamma point, minimal basis, coarse grid. Not converged; see
``docs/source/guide/nao.md``.
"""
from ase import Atoms
from mandacaru import Mandacaru

h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.8]], cell=[4.0, 4.0, 4.0], pbc=True)
h2.calc = Mandacaru(method="dft", xc="pbe",
                    basis={"name": "NAO", "size": "DZP", "integration_level": 0},
                    excited_state={"root": 0})
print(f"E_0 + omega = {h2.get_potential_energy():.6f} eV per cell")
print("forces (eV/A):")
print(h2.get_forces().round(4))
