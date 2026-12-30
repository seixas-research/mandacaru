"""Multigrid SCF of a NAO molecule at integration level 2: the same energy in less time.

``scf_options={"multigrid_scf": ...}`` chooses how the SCF reaches the target grid: ``"off"``
(single level), ``"cascadic"``, ``"vcycle"``, or ``"auto"`` (the default, the V-cycle at level 2).
All converge to the single-level answer. The times are wall-clock seconds of this machine; the
saving depends on the system (see ``docs/source/guide/nao.md``). A crystal takes the same key
in ``periodic_scf_options``.
"""
import time

from ase.build import molecule
from mandacaru import Mandacaru

reference = None
for mode in ("auto", "vcycle", "off"):
    water = molecule("H2O")
    water.center(vacuum=3.0)
    water.calc = Mandacaru(method="dft", xc="pbe",
                           basis={"name": "NAO", "size": "DZP", "integration_level": 2},
                           scf_options={"multigrid_scf": mode})
    start = time.perf_counter()
    energy = water.get_potential_energy()
    seconds = time.perf_counter() - start
    reference = energy if reference is None else reference
    print(f"{mode:7s} E = {energy:.8f} eV (difference from auto {energy - reference:+.1e} eV), {seconds:.1f} s")
