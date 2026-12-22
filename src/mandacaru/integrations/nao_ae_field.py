"""The density and the spin density of a ``NAO-AE`` crystal on a regular grid of its cell, as a ``VolumetricField``
(the cube and xsf writers take it): the native crystal evaluates the converged orbitals' density at the grid points."""

import numpy as np

from .. import _native
from ..analysis.fields import SamplingGrid, VolumetricField


def volumetric_field(result, quantity="density", index=0, *, state=0, component="auto", grid=None):
    """The ``"density"`` or ``"spin_density"`` (electrons per Bohr^3) of a ``NAO-AE`` crystal on ``grid`` (three
    counts along the cell vectors; default a step of about 0.2 Bohr); its ``integral`` is the electron count (the moment)."""
    request = result._request
    shape = [int(n) for n in grid or [max(int(np.ceil(np.linalg.norm(v) / 0.2)), 4) for v in np.asarray(request["cell"], dtype=float)]]
    raw = _native.nao_ae_crystal(result.context, **request, field_shape=shape)
    if f"field_{quantity}" not in raw:
        raise ValueError(f"a NAO-AE crystal has the volumetric fields 'density' and (spin-polarized only) 'spin_density', not {quantity!r}")
    data, step = np.asarray(raw[f"field_{quantity}"], dtype=float).reshape(shape), np.asarray(request["cell"], dtype=float) / np.asarray(shape, dtype=float)[:, None]
    dv, numbers = abs(np.linalg.det(step)), np.asarray(request["numbers"])
    sampling = SamplingGrid(_native.SpatialGrid(shape, [0.0, 0.0, 0.0], np.ascontiguousarray(step), periodic=True))
    return VolumetricField(quantity=quantity, data=data, grid=sampling, numbers=numbers, positions=np.asarray(request["positions"], dtype=float), charges=numbers.astype(float), units="Bohr^-3", integral=float(data.sum() * dv), norm=float(np.abs(data).sum() * dv), n_electrons=float(np.subtract(numbers.sum(), request["charge"])), context=result.context, index=None, occupation=None, component="real")
