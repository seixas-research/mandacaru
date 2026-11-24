"""Canonical method capabilities and scientific setup specifications."""

from __future__ import annotations
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Capability:
    """What a method can do.

    ``default_pool`` is the operator pool a quantum method uses when ``pool=`` is left
    out (``None`` for a classical method, which has no pool). The growing ADAPT methods
    default to ``"ceo"``; every other quantum method keeps ``"fermionic"``, because a
    fixed ansatz (``"vqe"``, ``ansatz="hva"``) and the search methods are built on the
    fermionic excitations. A spinor model (a molecule on a spin-orbit dataset) takes
    ``"spin-orbit"`` instead, whatever the method: its spin slots are not spins.
    """

    quantum: bool; forces: bool; periodic: bool = False; default_pool: str | None = None
    objective: str = "single"; solver: str = "mean-field"; learned: bool = False

METHODS = {
    "rhf": Capability(False, True), "uhf": Capability(False, True), "ghf": Capability(False, True),
    "dft": Capability(False, True, True),
    "vqe": Capability(True, True, True, "fermionic", "single", "vqe"),
    "adapt-vqe": Capability(True, True, True, "ceo", "single", "adapt"),
    "subspace-vqe": Capability(True, True, False, "fermionic", "subspace", "vqe"),
    "subspace-adapt-vqe": Capability(True, True, False, "ceo", "subspace", "adapt"),
    "vasqa": Capability(True, True, True, "fermionic", "single", "search"),
    "valsqa": Capability(True, True, True, "fermionic", "single", "search", True),
    "subspace-vasqa": Capability(True, True, True, "fermionic", "subspace", "search"),
    "subspace-valsqa": Capability(True, True, True, "fermionic", "subspace", "search", True),
}
from . import _native
from ._native import FUNCTIONALS as _FUNCTIONALS
from .resources import native_context

FUNCTIONALS = tuple(_FUNCTIONALS)
MAPPINGS = ("jordan_wigner", "parity", "bravyi_kitaev", "parity_reduced")


def _element_key(value):
    if value == "*":
        return value
    if isinstance(value, int) or str(value).isdigit():
        return str(int(value))
    from .models.elements import ELEMENTS

    try:
        return str(ELEMENTS.index(value))
    except ValueError:
        raise ValueError(f"unknown element {value!r}") from None


def basis_specification(value):
    spec = {"name": value} if isinstance(value, str) else dict(value)
    if "name" not in spec:
        return {
            "name": "per_element",
            "elements": {
                _element_key(key): basis_specification(val) for key, val in spec.items()
            },
        }
    name = spec.pop("name")
    if name == "HAO":
        if set(spec) - {"virtual_orbitals"}:
            raise TypeError("HAO accepts virtual_orbitals")
        return dict(name=name, **spec)
    if name == "NAO":
        from .models.radial import (
            DEFAULT_NAO_SIZE,
            DEFAULT_SPLIT_NORM,
            resolve_zeta,
            resolve_split_scheme,
        )

        if set(spec) - {"size", "r_c", "n_grid", "energy_shift", "zeta_split"}:
            raise TypeError(
                "NAO accepts size, r_c, n_grid, energy_shift and zeta_split"
            )
        zetas, polarization = resolve_zeta(spec.get("size", DEFAULT_NAO_SIZE))
        split, tails = resolve_split_scheme(spec.get("zeta_split"))
        radius = spec.get("r_c")
        if radius is None:
            shift = float(spec.get("energy_shift", 0.03))
            if not shift > 0:
                raise ValueError("energy_shift must be positive")
            radius = _native.energy_shift_radius(shift)
        return dict(name=name, r_c=radius, n_grid=spec.get("n_grid", 2000),
                    n_zeta=zetas, n_polarization=polarization,
                    split_norm=DEFAULT_SPLIT_NORM if split is None else split, tail_norms=tails)
    if name == "NAO-AE":
        from .models.radial import NAO_AE_DEFAULTS
        if set(spec) - NAO_AE_DEFAULTS.keys():
            raise TypeError(f"NAO-AE accepts {tuple(NAO_AE_DEFAULTS)}")
        result = dict(NAO_AE_DEFAULTS, **spec)
        result["onset"], result["width"], result["wall_radius"] = _native.nao_ae_wall_radii(result["onset"], result["width"])
        return dict(name=name, **result)
    if name in ("per_element", "gaussian"):
        return dict(name=name, **spec)
    if spec:
        raise TypeError("a named Gaussian recipe does not accept extra basis options")
    from .models.basis import parse_basis_name

    return {"name": "gaussian", "recipe": asdict(parse_basis_name(name))}


def available_methods():
    return tuple(METHODS)


@dataclass(frozen=True)
class QubitEstimate:
    n_qubits: int
    n_spatial_orbitals: int
    mapping: str


def estimate_qubits(atoms, *, basis="HAO", mapping="jordan_wigner", resources=None):
    """Count the native basis without constructing molecular integrals."""
    import json
    from .structure import geometry_value

    if mapping not in MAPPINGS:
        raise ValueError(f"expected a canonical mapping in {MAPPINGS}")
    context = native_context(resources)
    count = context.basis_size(
        geometry_value(atoms).native(),
        basis_spec=json.dumps(basis_specification(basis)),
    )
    return QubitEstimate(
        _native.register_qubits(mapping, _native.spin_orbital_count(count)), count, mapping
    )
