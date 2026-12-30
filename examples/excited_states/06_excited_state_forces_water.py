"""One excited state as the calculation: energy and analytic forces of water's first singlet.

With ``excited_state=``, ``get_potential_energy()`` returns ``E_0 + omega`` and ``get_forces()``
the gradient of that sum, so an ASE optimizer or dynamics run moves on the excited surface.
Root 0 here is the first singlet, 1B1 (1b1 -> 4a1*, oscillator strength 0.020), which is
dissociative: the hydrogens are pushed away from the oxygen.

The printed force includes what is left of the ground-state force at this ASE geometry, which is
not relaxed with this basis (about 1 eV/A). A real study relaxes the ground state first.
PAW-LCAO (needs the dataset library) with a DZP basis, not converged. The run takes about a minute
on two threads. See ``docs/source/guide/excited_states.md``.
"""
from ase.build import molecule
from mandacaru import Mandacaru

water = molecule("H2O")
water.center(vacuum=3.5)
water.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "DZP"},
                       grid_spacing=0.2,
                       excited_state={"root": 0, "spin": "singlet", "approximation": "tda"})
print(f"E_0 + omega = {water.get_potential_energy():.6f} eV")
print("forces on the excited surface (eV/A):")
print(water.get_forces().round(4))
water.calc.close()
