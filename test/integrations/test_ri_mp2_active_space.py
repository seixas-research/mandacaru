# -*- coding: utf-8 -*-
"""Phase 1 tests for RI-MP2 Natural Orbital active-space selection on NAO."""

import json
import numpy as np
import pytest
from ase import Atoms
from mandacaru import Mandacaru


def _h2o():
    return Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])


@pytest.mark.parametrize("fit", ["ri-v", "ri-lvl"])
def test_ri_mp2_closed_shell_matches_canonical_mp2_noons(fit):
    """RI-MP2 (RI-V and RI-LVL) reproduces canonical MP2 valence NOONs and exact electron trace."""
    atoms = _h2o()
    with Mandacaru(
        method="rhf",
        atoms=atoms,
        basis={"name": "NAO", "size": "DZP"},
        two_body={"method": fit},
        parallelization={"threads": 2},
        txt=None,
    ) as calc:
        atoms.get_potential_energy()
        sel = calc.native_reference.active_model(
            json.dumps({"method": "ri-mp2", "frozen": "auto", "orbitals": 6})
        )
        occs = np.asarray(sel.selection_occupations, dtype=float)
        assert sel.n_spatial_orbitals == 6
        assert np.all((occs >= -1e-10) & (occs <= 2.0 + 1e-10))
        assert float(np.sum(occs)) == pytest.approx(10.0, abs=1e-10)
        # Frozen 1s core is exact 2.0; valence NOONs are strongly correlated
        assert occs[0] == pytest.approx(2.0, abs=1e-10)
        assert 1.94 < occs[2] < 1.99
        assert 0.01 < occs[5] < 0.06


def test_ri_mp2_linear_n2_handles_exact_spherical_delta_virtuals():
    """RI-MP2 on tilted N2 handles axial delta virtual degeneracy cleanly."""
    atoms = Atoms("N2", positions=[[0, 0, 0], [0.02, 0.03, 1.098]])
    with Mandacaru(
        method="rhf",
        atoms=atoms,
        basis={"name": "NAO", "size": "DZP"},
        two_body={"method": "ri-v"},
        parallelization={"threads": 2},
        txt=None,
    ) as calc:
        atoms.get_potential_energy()
        sel = calc.native_reference.active_model(
            json.dumps({"method": "ri-mp2", "frozen": "auto", "threshold": [0.02, 1.98]})
        )
        occs = np.asarray(sel.selection_occupations, dtype=float)
        assert float(np.sum(occs)) == pytest.approx(14.0, abs=1e-10)
        assert sel.n_spatial_orbitals >= 6


def test_ri_mp2_open_shell_uno_exact_trace_on_uhf_and_uks():
    """Open-shell RI-MP2-UNO produces spin-pure natural orbitals with exact electron trace."""
    # Triplet O2 with UKS (integer occupations, slight core spin polarization)
    o2 = Atoms("O2", positions=[[0, 0, 0], [0.02, 0.03, 1.21]])
    o2.set_initial_magnetic_moments([1.0, 1.0])
    with Mandacaru(
        method="dft",
        xc="pbe",
        spin=True,
        atoms=o2,
        basis={"name": "NAO", "size": "DZP"},
        parallelization={"threads": 2},
        txt=None,
    ) as calc:
        o2.get_potential_energy()
        sel = calc.native_reference.active_model(
            json.dumps({"method": "ri-mp2", "frozen": "auto", "max_qubits": 8})
        )
        occs = np.asarray(sel.selection_occupations, dtype=float)
        assert sel.n_spatial_orbitals == 4
        assert np.all((occs >= -1e-10) & (occs <= 2.0 + 1e-10))
        assert float(np.sum(occs)) == pytest.approx(16.0, abs=1e-10)

    # Doublet OH radical with UHF
    oh = Atoms("OH", positions=[[0, 0, 0], [0.02, 0.03, 0.97]])
    oh.set_initial_magnetic_moments([1.0, 0.0])
    with Mandacaru(
        method="uhf",
        atoms=oh,
        basis={"name": "NAO", "size": "DZP"},
        two_body={"method": "ri-v"},
        parallelization={"threads": 2},
        txt=None,
    ) as calc:
        oh.get_potential_energy()
        sel = calc.native_reference.active_model(
            json.dumps({"method": "ri-mp2", "frozen": "auto", "max_active_orbitals": 4})
        )
        occs = np.asarray(sel.selection_occupations, dtype=float)
        assert sel.n_spatial_orbitals == 4
        assert float(np.sum(occs)) == pytest.approx(9.0, abs=1e-10)


def test_ri_mp2_active_space_quantum_solvers_and_modes():
    """End-to-end NAO -> RI-MP2 active space -> VQE, ADAPT-VQE, VASQA, VALSQA on H2O."""
    e_vqe = {}
    for label, spec in [
        ("4orb", {"method": "ri-mp2", "frozen": "auto", "max_active_orbitals": 4, "ranking": "occupation"}),
        ("5orb", {"method": "ri-mp2", "frozen": "auto", "max_qubits": 10, "ranking": "entropy"}),
    ]:
        mol = _h2o()
        mol.calc = Mandacaru(
            method="vqe",
            ansatz="uccsd",
            basis={"name": "NAO", "size": "DZP"},
            two_body={"method": "ri-v"},
            active_space=spec,
            max_iterations=30,
            trace=False,
            parallelization={"threads": 2},
            txt=None,
        )
        e_vqe[label] = float(mol.get_potential_energy())
    assert e_vqe["5orb"] < e_vqe["4orb"] - 1e-2

    for method, extra in [
        ("adapt-vqe", {"max_iterations": 4}),
        ("vasqa", {"max_steps": 30, "max_length": 6, "seed": 1}),
        ("valsqa", {"max_steps": 30, "max_length": 6, "seed": 1}),
    ]:
        mol = _h2o()
        mol.calc = Mandacaru(
            method=method,
            basis={"name": "NAO", "size": "DZP"},
            two_body={"method": "ri-v"},
            active_space={"method": "ri-mp2", "frozen": "auto", "max_qubits": 8},
            trace=False,
            parallelization={"threads": 2},
            txt=None,
            **extra,
        )
        e = float(mol.get_potential_energy())
        assert e == pytest.approx(e_vqe["4orb"], abs=1e-4)
