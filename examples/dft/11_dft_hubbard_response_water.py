"""The linear-response Hubbard U of a shell (Cococcioni and de Gironcoli), on water.

``hubbard_u`` names the shells; ``calc.hubbard_response()`` then gives the response U of each
shell of the converged molecule. Water with the O 2p shell is a quick demonstration of the call,
not a system that needs DFT+U. See ``docs/source/guide/dft_u.md``.
"""
from ase.build import molecule
from mandacaru import Mandacaru

water = molecule("H2O")
water.center(vacuum=3.0)
water.calc = Mandacaru(method="dft", xc="lda",
                       basis={"name": "NAO", "size": "SZ", "integration_level": 0},
                       hubbard_u={"O": {"l": "p", "U": 1.0}})
print(f"LDA+U energy: {water.get_potential_energy():.6f} eV")

response = water.calc.hubbard_response()
print("response U (eV):", response.hubbard_u(form="dudarev"))
