# -*- coding: utf-8 -*-
# file: test/algorithms/test_scf_checkpoint.py

# This code is part of Mandacaru.
# MIT License

"""The checkpoint of a self-consistent field through ``Mandacaru(...)``.

``checkpoint=``, ``checkpoint_every=`` and ``resume=`` write the state of a Hartree-Fock or crystal Kohn-Sham SCF
every few steps and continue from the last complete one: the continued run ends with the bits of the run that was
never stopped. A checkpoint of another system, method or option set, and a route the file does not carry, raise by
name. The rank-count independence and the real launch are in the Rust tests and the parity program of the
transport layer; here is the behavior of the public route. The crystal cases need ``MANDACARU_PAW_PATH``.
"""
import os

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV


def h2(stretch=0.74):
    """Small closed-shell molecule on a fixed real-space box."""
    return Atoms("H2", positions=[[0, 0, 0], [0, 0, stretch]], cell=[6] * 3)


def energy_and_forces(atoms, **options):
    atoms.calc = Mandacaru(method="rhf", grid_spacing=0.35, trace=False, **options)
    return atoms.get_potential_energy(), atoms.get_forces()


def test_a_molecule_resumes_with_the_bits_of_the_run_that_was_not_stopped(tmp_path):
    path = tmp_path / "scf.mnd"
    plain = energy_and_forces(h2())
    written = energy_and_forces(h2(), checkpoint=str(path), checkpoint_every=1)
    assert path.exists() and not list(tmp_path.glob("*.tmp*")) and len(list(tmp_path.iterdir())) == 1
    resumed = energy_and_forces(h2(), resume=str(path))
    for run in (written, resumed):
        assert run[0] == plain[0]
        assert np.array_equal(run[1], plain[1])


def test_a_checkpoint_of_another_system_or_option_set_or_a_missing_file_is_refused(tmp_path):
    path = tmp_path / "scf.mnd"
    energy_and_forces(h2(), checkpoint=str(path), checkpoint_every=1)
    with pytest.raises(ValueError, match="another calculation"):
        energy_and_forces(h2(stretch=0.8), resume=str(path))
    with pytest.raises(ValueError, match="another calculation"):
        energy_and_forces(h2(), resume=str(path), scf_options={"tolerance": 1e-8})
    with pytest.raises(ValueError, match="cannot open"):
        energy_and_forces(h2(), resume=str(tmp_path / "missing.mnd"))


def test_a_checkpoint_needs_its_cadence_and_the_routes_that_carry_it():
    with pytest.raises(ValueError, match="checkpoint_every"):
        Mandacaru(method="rhf", checkpoint_every=2, trace=False)
    with pytest.raises(ValueError, match="does not use"):
        Mandacaru(method="ghf", checkpoint="c.mnd", checkpoint_every=2, trace=False)
    atoms = h2()
    atoms.calc = Mandacaru(method="rhf", grid_spacing=0.35, checkpoint="c.mnd", trace=False)
    with pytest.raises(ValueError, match="checkpoint_every"):
        atoms.get_potential_energy()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.35, checkpoint="c.mnd", checkpoint_every=2, trace=False)
    with pytest.raises(NotImplementedError, match="no SCF checkpoint"):
        atoms.get_potential_energy()


@pytest.mark.skipif(not os.environ.get("MANDACARU_PAW_PATH"), reason="MANDACARU_PAW_PATH is not set")
def test_a_crystal_resumes_with_the_bits_of_the_run_that_was_not_stopped(tmp_path):
    path = tmp_path / "scf.mnd"

    def energy(**options):
        atoms = Atoms("LiH", cell=[[6.0, 0, 0], [0.4, 5.8, 0], [0.3, 0.2, 5.6]], pbc=True,
                      positions=[[2.0, 2.1, 2.2], [3.5, 2.2, 2.0]])
        atoms.calc = Mandacaru(
            method="dft", basis={"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}, grid_spacing=0.55,
            kpts={"size": (1, 1, 1), "gamma": True}, symmetry=False, trace=False,
            smearing={"method": "fermi-dirac", "width": 0.1},
            periodic_scf_options={"max_iterations": 400, "tolerance": 1e-9, "width_ha": 0.1 / HARTREE_TO_EV},
            **options)
        return atoms.get_potential_energy()

    written = energy(checkpoint=str(path), checkpoint_every=2)
    assert path.exists()
    assert energy(resume=str(path)) == written
