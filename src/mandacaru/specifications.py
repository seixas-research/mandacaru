"""Canonical method capabilities and scientific setup specifications."""

from __future__ import annotations
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Capability:
    """What a method can do (the engine's table, ``mandacaru_engine::methods``)."""

    quantum: bool; forces: bool; periodic: bool = False; default_pool: str | None = None
    objective: str = "single"; solver: str = "mean-field"; learned: bool = False; whole_pool: str | None = None

from . import _native

METHODS = {row.pop("name"): Capability(**row) for row in _native.method_table()}
from ._native import FUNCTIONALS as _FUNCTIONALS
from .resources import native_context

FUNCTIONALS = tuple(_FUNCTIONALS)
MAPPINGS = tuple(_native.MAPPINGS)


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
        from .pseudopotentials.families import lookup_family

        for key, val in spec.items():
            entry = val if isinstance(val, str) else dict(val).get("name")
            if lookup_family(entry) is not None:
                raise ValueError(f"basis entry {key!r}: {entry!r} is not accepted per element; each entry of a per-element basis is 'NAO' or a named Gaussian recipe (such as 'sto-3g'). "
                                 "PAW-LCAO is one basis for every atom, with per-element choices in its options, e.g. basis={'name': 'PAW-LCAO', 'size': {'O': 'DZP', '*': 'SZ'}}")
        return {"name": "per_element", "elements": {_element_key(key): basis_specification(val) for key, val in spec.items()}}
    name = spec.pop("name")
    if name == "NAO":
        from .models.radial import NAO_DEFAULTS, ZETA_NAMES, resolve_zeta
        if set(spec) - NAO_DEFAULTS.keys() or (spec.get("energy_shift") not in (None, False, 0, 0.0) and ("onset" in spec or "width" in spec)):
            raise TypeError(f"NAO accepts {tuple(NAO_DEFAULTS)} (energy_shift cannot be combined with explicit onset/width)")
        result = dict(NAO_DEFAULTS, **({"energy_shift": None} if "energy_shift" not in spec and ("onset" in spec or "width" in spec) else {}), **spec)
        result["n_zeta"], result["n_polarization"] = size = resolve_zeta(result.pop("size"))
        if size not in ZETA_NAMES.values() or repr(result["diffuse"]) not in ("0", "1", "2"):
            raise ValueError("NAO size is SZ to QZ2P (1-4 zetas, 0-2 polarization shells) and diffuse is 0, 1 or 2")
        if result["spin_orbit"] and result["relativity"] != "scalar":
            raise ValueError('NAO spin_orbit=True needs relativity="scalar" (the ZORA spin-orbit term of the scalar-relativistic basis)')
        result["onset"], result["width"], result["wall_radius"] = _native.nao_wall_radii(result["onset"], result["width"])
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


def estimate_qubits(atoms, *, basis="NAO", mapping="jordan_wigner", resources=None):
    """Count the native basis without constructing molecular integrals."""
    import json
    from .structure import geometry_value

    if mapping not in MAPPINGS:
        raise ValueError(f"expected a canonical mapping in {MAPPINGS}")
    context = native_context(resources)
    count = context.basis_size(geometry_value(atoms).native(), basis_spec=json.dumps(basis_specification(basis)))
    return QubitEstimate(_native.register_qubits(mapping, _native.spin_orbital_count(count)), count, mapping)
