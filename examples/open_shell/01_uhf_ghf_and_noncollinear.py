"""Open shells: triplet O2 (UHF and LDA with per-atom moments), GHF, and a noncollinear H2+.

The spin state follows the initial magnetic moments of the structure. A run of ``method="dft"``
reports ``N_alpha - N_beta`` through ``get_magnetic_moment()`` and the moment of each atom through
``get_magnetic_moments()``. ``method="ghf"`` is generalized Hartree-Fock on spinors. Moments given as
one 3-vector per atom start a noncollinear calculation. Minimal basis and coarse grids, so the
energies are not converged. The PAW-LCAO part needs the PAW dataset library.
"""
from ase import Atoms
from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0}

for method, options in (("uhf", {}), ("ghf", {}), ("dft", {"xc": "lda"})):
    o2 = Atoms("O2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.21]])
    o2.center(vacuum=3.5)
    o2.set_initial_magnetic_moments([1.0, 1.0])
    o2.calc = Mandacaru(method=method, basis=BASIS, **options)
    energy = o2.get_potential_energy()
    print(f"O2 {method:4s} E = {energy:.6f} eV")
    if method == "uhf":
        print(f"        (n_alpha, n_beta) = {o2.calc.result.num_particles}")
    if method == "dft":
        print(f"        moment = {o2.get_magnetic_moment():.3f}, per atom "
              f"{o2.get_magnetic_moments().round(3)}")

h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.06]], cell=[6.0, 6.0, 7.0])
h2.center()
h2.set_initial_magnetic_moments([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])     # along x
h2.calc = Mandacaru(method="dft", charge=1, grid_spacing=0.4,
                    basis={"name": "PAW-LCAO", "size": "SZ"})
print(f"H2+ spinor Kohn-Sham, moments along x: E = {h2.get_potential_energy():.6f} eV")
