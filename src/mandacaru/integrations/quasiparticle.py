"""The calculator's G0W0 requests: finding the converged crystal, the hand-off to the native
quasiparticle engine (``periodic::gw``) and the run-log block.

The numbers are Rust's; the option names are parsed there, so an unknown ``solvent_optical_mode``
raises ``ValueError`` naming the accepted values, and a metal, an unconverged crystal or a
molecule raises (``NotImplementedError``/``ValueError``) naming what is missing.
"""

from __future__ import annotations

from .. import _native
from ..analysis.quasiparticle import Quasiparticles, QuasiparticleBands, QuasiparticleDos
from . import kspace as _kspace
from .real_time import reference


def _crystal(calculation, request):
    state, periodic = reference(calculation, request)
    if not periodic:
        raise ValueError(f"{request} needs a crystal: a molecule has no G0W0 route")
    return state


def gw(calculation, **options):
    """One-shot G0W0 on the converged crystal, with its ``[G0W0 QUASIPARTICLE ENERGIES]`` block in the run log."""
    view = Quasiparticles(_native.Session.crystal_g0w0(
        _crystal(calculation, "get_gw"), atomic_units=calculation._atomic_units, **options))
    from .reporting import write_record

    write_record(calculation, "[G0W0 QUASIPARTICLE ENERGIES]", view)
    return view


def bands(calculation, quasiparticles, path, npoints, kpts):
    """The Kohn-Sham and quasiparticle bands of ``quasiparticles`` along a band path."""
    state = _crystal(calculation, "get_gw_bands")
    bandpath = _kspace.ase_path(calculation, path, npoints)
    raw = _native.Session.crystal_gw_bands(
        state, quasiparticles.qp_eigenvalues.tolist(), bandpath.kpts.tolist(),
        kpts=None if kpts is None else tuple(kpts), atomic_units=calculation._atomic_units)
    return QuasiparticleBands(raw, bandpath)


def dos(calculation, quasiparticles, energies, width):
    """The quasiparticle density of states of ``quasiparticles`` on ``energies``."""
    return QuasiparticleDos(_native.Session.crystal_gw_dos(
        _crystal(calculation, "get_gw_dos"), quasiparticles.qp_eigenvalues.tolist(),
        [float(e) for e in energies], width=width, atomic_units=calculation._atomic_units))
