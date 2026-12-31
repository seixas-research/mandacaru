# -*- coding: utf-8 -*-
"""Phase 3 tests: PBET + RI-MP2/DLPNO-MP2 active-space composition and ActiveSpaceSelector API."""

import numpy as np
import pytest
from ase import Atoms
from mandacaru import ActiveSpaceSelector, Mandacaru


def _water_dimer():
    # Two hydrogen-bonded water molecules (atoms 0..2 = active H2O, atoms 3..5 = environment H2O)
    return Atoms(
        "OH2OH2",
        positions=[
            [0.000, 0.000, 0.000],
            [0.757, 0.586, 0.000],
            [-0.757, 0.586, 0.000],
            [0.000, 0.000, 3.100],
            [0.757, 0.586, 3.100],
            [-0.757, 0.586, 3.100],
        ],
    )


def test_active_space_selector_facade_standalone_and_embedding():
    """ActiveSpaceSelector passes cleanly to Mandacaru(active_space=...) and .for_embedding(...)."""
    selector = ActiveSpaceSelector(
        method="ri-mp2",
        frozen="auto",
        max_qubits=8,
        ranking="occupation",
    )
    assert isinstance(selector, dict)
    assert selector["method"] == "ri-mp2"
    assert selector["max_qubits"] == 8

    h2o = Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    h2o.calc = Mandacaru(
        method="vqe",
        ansatz="uccsd",
        basis={"name": "NAO", "size": "DZP"},
        two_body={"method": "ri-v"},
        active_space=selector,
        max_iterations=25,
        trace=False,
        parallelization={"threads": 2},
        txt=None,
    )
    e_vqe = float(h2o.get_potential_energy())
    assert h2o.calc.n_qubits == 8
    assert e_vqe < -2065.0

    # Also test selector.select(calc) on a converged RHF reference
    h2o_ref = Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    with Mandacaru(
        method="rhf",
        atoms=h2o_ref,
        basis={"name": "NAO", "size": "DZP"},
        two_body={"method": "ri-v"},
        parallelization={"threads": 2},
        txt=None,
    ) as calc:
        h2o_ref.get_potential_energy()
        model = selector.select(calc)
        assert model.n_spatial_orbitals == 4
        assert float(np.sum(model.selection_occupations)) == pytest.approx(10.0, abs=1e-10)


@pytest.mark.parametrize("as_method", ["ri-mp2", "dlpno-mp2"])
def test_pbet_with_ri_mp2_and_dlpno_mp2_active_space_compression(as_method):
    """PBET active subsystem A compressed via RI-MP2 / DLPNO-MP2 preserves orthogonality to B
    and exact embedded reference energy, feeding directly into VQE and ADAPT-VQE."""
    dimer = _water_dimer()
    selector = ActiveSpaceSelector(
        method=as_method,
        max_qubits=8,
        ranking="occupation",
        t_cut_pno=1e-6 if as_method == "dlpno-mp2" else None,
        semicanonical=True if as_method == "dlpno-mp2" else None,
    )
    emb_spec = selector.for_embedding(
        active_atoms=[0, 1, 2],
        xc="pbe",
        frozen=1,
    )
    mol_vqe = dimer.copy()
    mol_vqe.calc = Mandacaru(
        method="vqe",
        ansatz="uccsd",
        basis={"name": "NAO", "size": "DZ", "integration_level": 0},
        embedding=emb_spec,
        max_iterations=30,
        trace=False,
        parallelization={"threads": 4},
        txt=None,
    )
    e_vqe = float(mol_vqe.get_potential_energy())
    report = mol_vqe.calc.result.embedding
    assert mol_vqe.calc.n_qubits == 8
    assert report["projector_residual"] < 1e-10
    assert report["active_space"]["method"] == as_method
    assert report["active_space"]["active_orbitals"] == 4
    assert report["active_space"]["qubits"] == 8
    assert report["active_space"]["mp2_correlation_Ha"] < 0.0
    # VQE energy must be strictly below the embedded reference energy
    ref_ev = report["energy"]["reference"] * 27.211386245988
    assert e_vqe < ref_ev - 1e-4

    # ADAPT-VQE on the exact same PBET + MP2 compressed active space
    mol_adapt = dimer.copy()
    mol_adapt.calc = Mandacaru(
        method="adapt-vqe",
        basis={"name": "NAO", "size": "DZ", "integration_level": 0},
        embedding=emb_spec,
        max_iterations=12,
        trace=False,
        parallelization={"threads": 4},
        txt=None,
    )
    e_adapt = float(mol_adapt.get_potential_energy())
    assert e_adapt < ref_ev - 1e-4
    assert e_adapt == pytest.approx(e_vqe, abs=5e-2)


def test_pbet_open_shell_ri_mp2_compression():
    """Open-shell PBET (OH radical embedded in H2O) with RI-MP2 active-space compression."""
    oh_h2o = Atoms(
        "OHOH2",
        positions=[
            [0.000, 0.000, 0.000],
            [0.020, 0.030, 0.970],
            [0.000, 0.000, 3.200],
            [0.757, 0.586, 3.200],
            [-0.757, 0.586, 3.200],
        ],
    )
    oh_h2o.set_initial_magnetic_moments([1.0, 0.0, 0.0, 0.0, 0.0])
    selector = ActiveSpaceSelector(method="ri-mp2", max_qubits=10)
    emb_spec = selector.for_embedding(
        active_atoms=[0, 1],
        xc="pbe",
        reference="uks",
        frozen=1,
    )
    oh_h2o.calc = Mandacaru(
        method="vqe",
        ansatz="uccsd",
        basis={"name": "NAO", "size": "DZ", "integration_level": 0},
        embedding=emb_spec,
        max_iterations=20,
        trace=False,
        parallelization={"threads": 4},
        txt=None,
    )
    e = float(oh_h2o.get_potential_energy())
    report = oh_h2o.calc.result.embedding
    assert oh_h2o.calc.n_qubits == 10
    assert report["projector_residual"] < 1e-10
    assert report["active_space"]["method"] == "ri-mp2"
    assert report["active_space"]["mp2_correlation_Ha"] < 0.0
    assert np.isfinite(e)
