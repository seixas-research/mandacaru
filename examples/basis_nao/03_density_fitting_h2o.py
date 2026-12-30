"""Exact exchange by a density fit: PBE0 water with Cholesky, RI-V and RI-LVL.

``two_body={"method": "ri-v"}`` fits every pair density by every auxiliary function of the
molecule; ``"ri-lvl"`` by the auxiliary functions of the two atoms of the pair. The default is the
pivoted Cholesky route, which the fits are compared against (``NAO`` with a functional that has
exact exchange). See ``docs/source/guide/nao.md``.
"""
from ase.build import molecule
from mandacaru import Mandacaru

reference = None
for method in ("cholesky", "ri-v", "ri-lvl"):
    water = molecule("H2O")
    water.center(vacuum=3.0)
    water.calc = Mandacaru(method="dft", xc="pbe0",
                           basis={"name": "NAO", "size": "DZP", "integration_level": 0},
                           two_body={"method": method})
    energy = water.get_potential_energy()
    reference = energy if reference is None else reference
    print(f"{method:8s} E = {energy:.6f} eV (difference from Cholesky {1000 * (energy - reference):+.3f} meV)")
