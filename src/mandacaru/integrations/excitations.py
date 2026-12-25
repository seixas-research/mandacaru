"""The calculator's excited-state request: finding the converged reference, the hand-off to the
native linear-response solver and the run-log block.

The numbers are Rust's (``molecular::excitations`` for a molecule, ``periodic::optics::bse`` for a
crystal); the option names are parsed there too, so an unknown ``approximation``, ``spin`` or
``kernel`` raises ``ValueError`` naming the accepted values, and an unsupported reference raises
``NotImplementedError`` naming what is missing.
"""

from __future__ import annotations

from .. import _native
from ..analysis.excitations import CrystalExcitations, Excitations


def _reference(calculation, atoms=None):
    """The native mean-field state of a converged molecule, or a crystal's native periodic result,
    running the calculation (at ``atoms``, when given) if needed."""
    if calculation.capabilities.quantum:
        raise ValueError(
            "get_excitations and get_dipole_moment read a mean-field state: they need method='dft', "
            f"'rhf', 'uhf' or 'ghf' (closed shell, open shell or two-component), not the correlated quantum state of method={calculation.method!r} "
            "(energy_levels and the subspace methods give the excited states of a quantum run)"
        )
    from ..structure import geometry_value

    target = calculation._attached_atoms if atoms is None else atoms
    if calculation.result is None or atoms is not None or (
        target is not None and calculation._geometry is not None
        and not calculation._geometry.same_as(geometry_value(target))
    ):
        if target is None:
            raise RuntimeError("run a calculation before asking for excitations")
        calculation.get_property("energy", target)
    if calculation.result.periodic is not None:
        return calculation.result.periodic
    reference = calculation.result.reference or (calculation.result if hasattr(calculation.result, "propagate") else None)
    if reference is None:
        raise ValueError("this calculation kept no mean-field state to respond")
    return reference


def excitations(calculation, num_states=5, *, approximation="tda", spin=None,
                kernel="adiabatic", tolerance=1e-5, max_iterations=200, **crystal):
    from .reporting import write_excitations, write_record

    reference = _reference(calculation)
    if reference is calculation.result or calculation.result.periodic is not None:
        view = CrystalExcitations((reference.response if reference is calculation.result else _native.Session.crystal_excitations)(
            reference, num_states=num_states, approximation=approximation, spin=spin, kernel=kernel,
            tolerance=tolerance, max_iterations=max_iterations, atomic_units=calculation._atomic_units, **crystal))
        write_record(calculation, "[EXCITED STATES]", view)
        return view
    native = _native.Session.molecular_excitations(
        reference, num_states=num_states, approximation=approximation, spin=spin,
        kernel=kernel or "adiabatic", tolerance=tolerance, max_iterations=max_iterations, **crystal,
    )
    view = Excitations(native, atomic_units=calculation._atomic_units,
                       context=calculation.result.context)
    write_excitations(calculation, view, tolerance=tolerance)
    return view


def dipole_moment(calculation, atoms=None):
    """``get_dipole_moment``: the native reference's moment in ASE units (e*A; a crystal's result
    raises ``NotImplementedError`` naming ``get_polarization``)."""
    return _reference(calculation, atoms).dipole_moment(atomic_units=False)
