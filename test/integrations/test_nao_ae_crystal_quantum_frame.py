# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_ae_crystal_quantum_frame.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""A quantum method on a ``NAO-AE`` crystal whose Gamma levels are degenerate (a helium atom in a
cube with a polarization shell, so an empty p-like triplet): the orbitals of its model have a frame
that belongs to the crystal, so an active space that cuts the triplet gives one energy when the
crystal is turned by a quarter turn and when another thread count is used."""

from __future__ import annotations

import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native

BASIS = {"name": "NAO-AE", "size": "SZP", "integration_level": 0, "points": 200}


def energy(turned=False, threads=1):
    atoms = Atoms("He", positions=[(0.0, 0.0, 0.0)], cell=[2.0] * 3, pbc=True)
    if turned:
        atoms.rotate(90.0, (0.0, 0.0, 1.0), rotate_cell=True)
    atoms.calc = Mandacaru(method="vqe", basis=BASIS, grid_spacing=0.6, kpts=(1, 1, 1),
                           parallelization={"threads": threads},
                           active_space={"orbitals": 2}, trace=False)
    return atoms.get_potential_energy()


def test_a_level_no_operator_resolves_is_warned_and_logged(monkeypatch, tmp_path):
    """No small crystal has such a level, so the model is reported as holding one: the run goes
    through, warns and writes the block."""
    build = _native.nao_ae_crystal_model

    class Unresolved:
        unframed_levels = [(-0.5, 2)]

        def __init__(self, model):
            self._model = model

        def __getattr__(self, name):
            return getattr(self._model, name)

    def unresolved(*args, **kwargs):
        model, *rest = build(*args, **kwargs)
        return (Unresolved(model), *rest)

    monkeypatch.setattr(_native, "nao_ae_crystal_model", unresolved)
    atoms = Atoms("He", positions=[(0.0, 0.0, 0.0)], cell=[2.0] * 3, pbc=True)
    atoms.calc = Mandacaru(method="vqe", basis={**BASIS, "points": 100}, grid_spacing=0.6,
                           kpts=(1, 1, 1), txt=str(tmp_path / "run.txt"), trace=False)
    with pytest.warns(RuntimeWarning, match="2-fold degenerate level"):
        atoms.get_potential_energy()
    assert "[DEGENERATE FRAME]" in (tmp_path / "run.txt").read_text()


def test_a_degenerate_crystal_model_is_the_same_turned_and_with_more_threads():
    reference = energy()
    # Without the frame the eigensolver's choice inside the triplet shows as 2e-5 eV here.
    assert abs(energy(turned=True) - reference) < 2e-6
    assert abs(energy(threads=2) - reference) < 1e-6
