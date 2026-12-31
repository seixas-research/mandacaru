# -*- coding: utf-8 -*-
# file: __init__.py

# This code is part of Mandacaru. 
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br> 

from importlib import import_module
from .version import __version__

_LAZY = {
    "Mandacaru": (".calculation", "Mandacaru"),
    "estimate_qubits": (".specifications", "estimate_qubits"),
    "ActiveSpaceSelector": (".active_space", "ActiveSpaceSelector"),
    "Geometry": (".structure", "Geometry"),
    "CalculationResources": (".resources", "CalculationResources"),
    "Viewer3D": (".utils.viewer", "Viewer3D"),
    "Camera": (".utils.viewer", "Camera"),
    "solve_eliashberg": (".integrations.properties_ext", "solve_eliashberg"),
    "approximate_bcs": (".integrations.properties_ext", "approximate_bcs"),
}


def __getattr__(name):
    # Lazy so `import mandacaru` stays light; `from mandacaru import Mandacaru` is
    # the recommended entry point.
    if name in _LAZY:
        mod, attr = _LAZY[name]
        return getattr(import_module(mod, __name__), attr)
    raise AttributeError(f"module 'mandacaru' has no attribute {name!r}")


__all__ = ["__version__", *_LAZY]
