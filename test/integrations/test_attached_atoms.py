"""A calculator holds its attached ``Atoms`` weakly: dropping the atoms frees the calculator and
its native results at once, without waiting for the cyclic garbage collector, and a calculator
whose atoms were dropped still runs on the geometry it was attached with."""

import gc
import weakref

from ase import Atoms

from mandacaru import Mandacaru


def h2(distance=0.74):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[8.0] * 3, pbc=False)
    atoms.center()
    return atoms


def test_dropping_the_atoms_frees_the_calculator_without_the_cycle_collector():
    gc.collect()
    gc.disable()
    try:
        atoms = h2()
        atoms.calc = Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "SZ"})
        atoms.get_potential_energy()
        reference = weakref.ref(atoms.calc)
        del atoms
        assert reference() is None
    finally:
        gc.enable()


def test_a_calculator_keeps_the_geometry_of_dropped_atoms():
    atoms = h2()
    calc = Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "SZ"})
    atoms.calc = calc
    atoms.get_potential_energy()
    del atoms
    gc.collect()
    assert calc._attached_atoms is not None
    assert calc.run() is not None
