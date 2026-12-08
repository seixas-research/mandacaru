"""The kinetic energy density and the electron localization function through ASE.

The fields are formed in Rust (``molecular::observables::kinetic``) and reach Python as the
quantities ``"kinetic_energy_density"`` and ``"elf"`` of ``volumetric_field``. This module gives
them their names: the calculator getters of :class:`OrbitalFields` and, on ASE's ``Atoms``, two
thin delegators in the manner of ``get_potential_energy`` that take the attached calculator,
raise ``RuntimeError`` without one and ``PropertyNotImplementedError`` when it has no such method,
and otherwise call ``calc.<name>(atoms, **options)``. They hold no numerics and add no options.

``Atoms`` has no ``get_kinetic_energy_density`` and no ``get_elf``; the delegators are added once,
when this module is imported (``from mandacaru import Mandacaru`` imports it; a bare
``import mandacaru`` does not, to stay free of ASE). A name ``Atoms`` already has is never
replaced: a future ASE that defines one makes the import emit a ``RuntimeWarning`` naming the
calculator method that still reaches Mandacaru's field. In particular ``Atoms.get_kinetic_energy``
stays ASE's nuclear kinetic energy of the momenta, which its molecular dynamics, thermostats and
``get_total_energy`` read.
"""

import warnings

from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError

METHODS = ("get_kinetic_energy_density", "get_elf")


class OrbitalFields:
    """Getters of a calculator whose mean-field state has orbitals (``ASEProperties`` inherits them)."""

    def _orbital_field(self, quantity, atoms, grid, grid_spacing):
        calculation = self._calculation_owner()
        if calculation.result is None or atoms is not None:
            atoms = calculation._attached_atoms if atoms is None else atoms
            if atoms is None:
                raise RuntimeError(f"run a calculation before requesting {quantity}")
            calculation.get_property("energy", atoms)
        return calculation.volumetric_field(quantity, grid=grid, grid_spacing=grid_spacing).data

    def get_kinetic_energy_density(self, atoms=None, *, grid=None, grid_spacing=None):
        """The Kohn-Sham kinetic energy density ``tau(r) = 1/2 sum_i f_i |grad psi_i(r)|^2``
        of a converged molecule, summed over spins, in Hartree per cubic Bohr, as an array of
        the grid's shape (``grid_spacing`` in Angstrom resamples it on a finer grid).

        It is formed in Rust from the orbitals of the density matrix with the analytic gradients
        of the basis functions, positive everywhere, and its integral
        (``volumetric_field("kinetic_energy_density").integral``) is the Kohn-Sham kinetic energy
        of those orbitals. On PAW-LCAO it is the density of the smooth orbitals, the convention of
        ``volumetric_field("density")``: the one-center parts are not added to either, so
        ``tau`` and the density combine consistently. ``method="dft"`` (or ``"rhf"``,
        ``"uhf"``); a correlated method raises ``ValueError``, a two-component reference and a
        crystal (it has no volumetric field yet) ``NotImplementedError``.
        Not ASE's ``Atoms.get_kinetic_energy``, which is the nuclear kinetic energy of the momenta.
        """
        return self._orbital_field("kinetic_energy_density", atoms, grid, grid_spacing)

    def get_elf(self, atoms=None, *, grid=None, grid_spacing=None):
        """The electron localization function (Becke and Edgecombe, J. Chem. Phys. 92, 5397;
        Savin et al., Angew. Chem. Int. Ed. 31, 187) of a converged molecule, in ``[0, 1]``,
        as an array of the grid's shape.

        ``ELF = 1 / (1 + (D / D_h)^2)`` with ``D = sum_s [tau_s - |grad n_s|^2 / (8 n_s)]`` and
        ``D_h = sum_s 3/10 (6 pi^2)^(2/3) n_s^(5/3)`` over the spin channels (a closed shell and
        its unrestricted form give the same field). It is one where a single orbital fills the
        density and about one half in a uniform gas. Where the total density is below
        ``1e-8`` electrons per cubic Bohr the ratio is not defined and the ELF is zero; it is
        never NaN (``volumetric_field("elf").integral`` alone is NaN: the integral of a ratio is
        not a quantity). On PAW-LCAO the density and ``tau`` are those of the smooth orbitals (see
        :meth:`get_kinetic_energy_density`). The method and refusals are those of
        :meth:`get_kinetic_energy_density`.
        """
        return self._orbital_field("elf", atoms, grid, grid_spacing)


def _delegator(name):
    def method(self, **options):
        if self.calc is None:
            raise RuntimeError("Atoms object has no calculator.")
        getter = getattr(self.calc, name, None)
        if getter is None:
            raise PropertyNotImplementedError(
                f"{name} is not implemented by the {type(self.calc).__name__} calculator")
        return getter(self, **options)

    method.__name__ = name
    method.__qualname__ = f"Atoms.{name}"
    method.__doc__ = f"``calc.{name}(atoms, **options)`` of the attached calculator (Mandacaru's)."
    method.mandacaru_delegator = True
    return method


def install():
    """Add the delegators to ``Atoms``; a name it already has is left alone and reported."""
    for name in METHODS:
        existing = getattr(Atoms, name, None)
        if existing is None:
            setattr(Atoms, name, _delegator(name))
        elif not getattr(existing, "mandacaru_delegator", False):
            warnings.warn(
                f"ase.Atoms already defines {name}, which Mandacaru does not replace: "
                f"atoms.calc.{name}(atoms) still returns Mandacaru's field",
                RuntimeWarning, stacklevel=2)


install()
