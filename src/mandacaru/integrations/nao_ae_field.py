"""The density and the spin density of a ``NAO-AE`` crystal on a regular grid of its cell, as a ``VolumetricField``
(the cube and xsf writers take it): the native crystal evaluates the converged orbitals' density at the grid points."""

from ..analysis.fields import SamplingGrid, VolumetricField


def volumetric_field(result, quantity="density", index=0, *, state=0, component="auto", grid=None):
    """The ``"density"`` or ``"spin_density"`` (electrons per Bohr^3) of a ``NAO-AE`` crystal on ``grid`` (three
    counts along the cell vectors; default a step of about 0.2 Bohr); its ``integral`` is the electron count (the moment)."""
    grid_spec = getattr(grid, "shape", grid)
    shape = None if grid_spec is None else [int(n) for n in grid_spec]
    raw = result._raw["crystal_state"].volumetric_field(quantity, shape, charge=float(result._request["charge"]))
    return VolumetricField(
        quantity=quantity,
        data=raw["data"],
        grid=SamplingGrid(raw["grid"]),
        numbers=raw["numbers"],
        positions=raw["positions"],
        charges=raw["charges"],
        units="Bohr^-3",
        integral=float(raw["integral"]),
        norm=float(raw["norm"]),
        n_electrons=float(raw["n_electrons"]),
        context=result.context,
        index=None,
        occupation=None,
        component="real",
    )
