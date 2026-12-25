"""The calculator's X-ray absorption request and the core-hole PAW dataset generator.

The spectrum (``periodic::optics::xas``) and the dataset (``paw::generate::core_hole``) are
Rust's. This module finds the converged crystal, hands the options across, wraps the result and
writes the run-log block. An unknown ``core_hole``, ``broadening`` or ``relativity`` raises
``ValueError`` naming the accepted values; an absorbing atom whose dataset has no core state of
the shell raises in the engine; a core hole the dataset was not generated with runs as the
dataset's own and warns (``RuntimeWarning``, and a ``warning`` line in the block).
"""

from __future__ import annotations

import os
import warnings

from .. import _native
from ..analysis.xas import XasSpectrum
from ..basis.relativity import _resolve as _resolve_relativity
from .real_time import reference


def xas(calculation, energies, **options):
    """The XAS / XANES spectrum of a converged molecule (`NAO-AE`) or crystal (`NAO-AE` / `PAW-LCAO`),
    with its ``[XAS / XANES]`` block."""
    state, periodic = reference(calculation, "get_xas")
    if not periodic:
        # Molecular NAO-AE XAS / XANES (kpts is periodic-only)
        mol_opts = {k: v for k, v in options.items() if k != "kpts"}
        if options.get("kpts") is not None:
            raise ValueError("kpts is only valid for periodic XAS calculations")
        raw = _native.Session.molecular_xas(
            state, energies=[float(e) for e in energies], atomic_units=calculation._atomic_units, **mol_opts)
    elif state is calculation.result:
        # Periodic NAO-AE crystal XAS / XANES
        cstate = state._raw.get("crystal_state")
        if cstate is None:
            raise NotImplementedError("get_xas needs the retained NAO-AE crystal state")
        raw = cstate.xas(
            energies=[float(e) for e in energies], atomic_units=calculation._atomic_units, **options)
    else:
        raw = _native.Session.crystal_xas(
            state, energies=[float(e) for e in energies], atomic_units=calculation._atomic_units, **options)
    for message in raw["warnings"]:
        warnings.warn(message, RuntimeWarning, stacklevel=4)
    view = XasSpectrum(raw)
    from .reporting import write_record

    write_record(calculation, "[XAS / XANES]", view)
    return view


def generate_core_hole_paw(symbol, *, core_hole, path, xc="pbe", relativity="scalar"):
    """Write the PAW-LCAO dataset of ``symbol`` with the core hole ``core_hole`` to ``path``
    (a JSON file; a folder of such files named ``<symbol>.json`` is a ``paw_dataset=``)."""
    if not isinstance(symbol, str):
        raise TypeError("symbol must be an element symbol")
    return _native.Session.generate_core_hole_paw(
        symbol, functional=xc, relativity=_resolve_relativity(relativity),
        core_hole=core_hole, output_path=os.fspath(path))
