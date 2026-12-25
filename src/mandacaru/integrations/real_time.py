"""The calculator's real-time and dielectric-function requests: finding the converged reference,
the hand-off to the native propagator or response and the run-log block.

The numbers are Rust's (``molecular::realtime`` for a molecule, ``periodic::optics::realtime``
and ``periodic::optics::dielectric`` for a crystal); the option names are parsed there, so an
unknown ``direction``, ``kick``, ``gauge``, ``propagator`` or ``kernel`` raises ``ValueError`` naming the accepted values, a step above the
propagator's ``dt W`` bound raises ``ValueError`` naming ``time_step``, and an unsupported
reference raises ``NotImplementedError`` naming what is missing.
"""

from __future__ import annotations

import time

from .. import _native
from ..analysis.real_time import DielectricFunction, RealTime


def reference(calculation, request="get_real_time"):
    """The converged mean-field state that ``request`` reads, running the calculation if needed:
    a molecule's native mean field, or a crystal's native periodic result (``periodic=True``)."""
    if calculation.capabilities.quantum:
        raise ValueError(
            f"{request} reads a mean-field state: it needs method='dft', 'rhf', 'uhf' or 'ghf', "
            f"not the correlated quantum state of method={calculation.method!r}"
        )
    if calculation.result is None:
        atoms = calculation._attached_atoms
        if atoms is None:
            raise RuntimeError(f"run a calculation before {request}")
        calculation.calculate(atoms, properties=("energy",))
    if calculation.result.periodic is not None:
        return calculation.result.periodic, True
    mean_field = calculation.result.reference or (calculation.result if hasattr(calculation.result, "propagate") else None)
    if mean_field is None:
        raise ValueError("this calculation kept no mean-field state to propagate")
    return mean_field, mean_field is calculation.result


def real_time(calculation, duration=40.0, time_step=0.005, *, direction="x", strength=0.002,
              kick="density", gauge=None, propagator="etrs", corrector_tolerance=1e-6,
              max_energy_drift=0.05, kernel="adiabatic", kpts=None):
    state, periodic = reference(calculation)
    started = time.perf_counter()
    run = state.propagate if state is calculation.result else _native.Session.crystal_real_time if periodic else _native.Session.molecular_real_time
    data = run(state, direction=direction, strength=strength, time_step=time_step,
               duration=duration, atomic_units=calculation._atomic_units, kick=kick, gauge=gauge,
               kernel=kernel, propagator=propagator, corrector_tolerance=corrector_tolerance,
               max_energy_drift=max_energy_drift, kpts=None if kpts is None else tuple(kpts))
    seconds = time.perf_counter() - started
    view = RealTime(data, atomic_units=calculation._atomic_units,
                    context=calculation.result.context)
    from .reporting import write_real_time

    write_real_time(calculation, view, seconds=seconds)
    return view


def dielectric_function(calculation, energies=None, damping=0.1, **options):
    state, periodic = reference(calculation, "get_dielectric_function")
    if not periodic:
        raise ValueError("get_dielectric_function needs a crystal; a molecule has get_excitations")
    view = DielectricFunction((state.dielectric if state is calculation.result else _native.Session.crystal_dielectric_function)(
        state, energies=energies, damping=damping, atomic_units=calculation._atomic_units,
        **options))
    from .reporting import write_record

    write_record(calculation, "[DIELECTRIC FUNCTION]", view)
    return view


def eels_spectrum(calculation, q_fractional, energies=None, damping=0.5, **options):
    from ..analysis.real_time import EelsSpectrum

    state, periodic = reference(calculation, "get_eels_spectrum")
    if not periodic:
        raise ValueError("get_eels_spectrum needs a periodic crystal")
    if state is calculation.result:
        raise NotImplementedError("get_eels_spectrum is not built for a NAO-AE crystal; use PAW-LCAO")
    return EelsSpectrum(_native.Session.crystal_eels_spectrum(
        state, list(q_fractional), energies=energies, damping=damping,
        atomic_units=calculation._atomic_units, **options))
