"""The ``Atoms`` a calculator is attached to, held weakly."""

import weakref

from ase import Atoms


class WeakAttachedAtoms:
    """A calculator attribute holding its ``Atoms`` weakly. A strong reference would close a cycle
    with ``Atoms.calc`` that keeps every native result alive until the cyclic collector runs. The
    attribute reads the live ``Atoms``; if the caller dropped it, the geometry it had when it was
    attached."""

    def __set_name__(self, owner, name):
        self.key = "_weak_" + name

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        held = instance.__dict__.get(self.key)
        if held is None:
            return None
        live = held[0]()
        return live if live is not None else held[1]

    def __set__(self, instance, atoms):
        if atoms is None:
            instance.__dict__[self.key] = None
            return
        try:
            snapshot = atoms.copy() if isinstance(atoms, Atoms) else atoms
            instance.__dict__[self.key] = (weakref.ref(atoms), snapshot)
        except TypeError:
            instance.__dict__[self.key] = (lambda: atoms, atoms)
