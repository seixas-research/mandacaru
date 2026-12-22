"""Optional ASE adapter for the application-independent calculation API."""

from ase import Atoms
from ase.calculators.calculator import (
    Calculator,
    all_changes,
    PropertyNotImplementedError,
)
from ..calculation import Mandacaru
from .ase_properties import ASEProperties
from ..structure import geometry_value


def geometry_from_atoms(atoms):
    """Copy an ASE geometry into native ownership in Bohr."""
    return geometry_value(atoms).native()


def atoms_from_geometry(geometry):
    native = geometry.native()
    from ..units import to_angstrom

    atoms = Atoms(
        numbers=native.numbers, positions=to_angstrom(native.positions_bohr),
        cell=to_angstrom(native.cell_bohr), pbc=native.pbc,
    )
    atoms.set_initial_magnetic_moments(geometry.magnetic_moments if geometry.moment_vectors is None else geometry.moment_vectors)
    if geometry.ghosts:
        atoms.set_array("ghost", [i in geometry.ghosts for i in range(len(atoms))])
    return atoms


class ASECalculator(ASEProperties, Calculator):
    def __init__(self, calculation=None, **options):
        super().__init__()
        if calculation is not None and options:
            raise ValueError("supply either a calculation or its constructor options")
        self.calculation = Mandacaru(**options) if calculation is None else calculation

    @property
    def implemented_properties(self):
        return self.calculation.implemented_properties

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        try:
            # The Atoms object itself, not its geometry: the calculation keeps the
            # attached atoms to rerun for a changed geometry.
            self.calculation.calculate(
                atoms if atoms is not None else self.atoms, properties=properties
            )
        except NotImplementedError as exc:
            raise PropertyNotImplementedError(str(exc)) from exc
        self.results = dict(self.calculation.results)

    def close(self):
        self.calculation.close()
