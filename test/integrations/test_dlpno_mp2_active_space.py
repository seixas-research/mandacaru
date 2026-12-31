# -*- coding: utf-8 -*-
"""Phase 2 tests for DLPNO-MP2 Natural Orbitals (local RI-LVL/RI-V, Pipek-Mezey, T_CutPairs,
T_CutPNO, SC-DLPNO-MP2) and NAO energy_shift=0.01 eV default."""

import json
import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from mandacaru import Mandacaru
from mandacaru.specifications import basis_specification


def test_nao_default_energy_shift_and_legacy_opt_out():
    """NAO defaults to energy_shift=0.01 eV; explicit onset/width or energy_shift=None uses legacy box."""
    default_spec = basis_specification("NAO")
    assert default_spec["energy_shift"] == pytest.approx(0.01)

    legacy_none = basis_specification({"name": "NAO", "energy_shift": None})
    assert legacy_none["energy_shift"] is None

    legacy_onset = basis_specification({"name": "NAO", "onset": 3.0})
    assert legacy_onset["energy_shift"] is None
    assert legacy_onset["onset"] == pytest.approx(3.0 / 0.529177210903, rel=1e-4)

    with pytest.raises(TypeError):
        basis_specification({"name": "NAO", "energy_shift": 0.02, "onset": 3.0})


def test_dlpno_mp2_converges_to_ri_mp2_on_ethanol():
    """Tightening T_CutPNO and T_CutPairs systematically converges DLPNO-MP2 NOONs toward RI-MP2."""
    ethanol = molecule("CH3CH2OH")
    n_e = float(sum(ethanol.get_atomic_numbers()))  # 26 electrons

    with Mandacaru(
        method="rhf",
        atoms=ethanol,
        basis={"name": "NAO", "size": "DZ"},
        two_body={"method": "ri-lvl"},
        parallelization={"threads": 4},
        txt=None,
    ) as calc:
        ethanol.get_potential_energy()
        ref = calc.native_reference.active_model(
            json.dumps({"method": "ri-mp2", "frozen": "auto", "orbitals": 14})
        )
        ref_occs = np.sort(np.asarray(ref.selection_occupations, dtype=float))[::-1]
        assert float(np.sum(ref_occs)) == pytest.approx(n_e, abs=1e-10)

        # Tighten (t_cut_pno, t_cut_pairs, full_domains) from loose -> medium -> tight
        configs = [
            {"t_cut_pno": 1e-4, "t_cut_pairs": 1e-3, "localization": "pipek-mezey"},
            {"t_cut_pno": 1e-6, "t_cut_pairs": 1e-4, "localization": "pipek-mezey"},
            {"t_cut_pno": 1e-8, "t_cut_pairs": 0.0, "full_domains": True, "localization": "pipek-mezey"},
        ]
        max_diffs = []
        for cfg in configs:
            spec = {"method": "dlpno-mp2", "frozen": "auto", "orbitals": 14, **cfg}
            sel = calc.native_reference.active_model(json.dumps(spec))
            occs = np.sort(np.asarray(sel.selection_occupations, dtype=float))[::-1]
            assert float(np.sum(occs)) == pytest.approx(n_e, abs=1e-10)
            assert np.all((occs >= -1e-10) & (occs <= 2.0 + 1e-10))
            max_diffs.append(float(np.max(np.abs(occs - ref_occs))))

        # Systematic convergence toward canonical RI-MP2 NOONs
        assert max_diffs[1] < max_diffs[0]
        assert max_diffs[2] < max_diffs[1]
        assert max_diffs[2] < 5e-4

        # Fast semi-canonical SC-DLPNO-MP2 mode preserves exact trace and valid NOONs
        sc = calc.native_reference.active_model(
            json.dumps({
                "method": "dlpno-mp2",
                "frozen": "auto",
                "max_qubits": 12,
                "t_cut_pno": 1e-6,
                "t_cut_pairs": 1e-4,
                "localization": "pipek-mezey",
                "semicanonical": True,
            })
        )
        sc_occs = np.asarray(sc.selection_occupations, dtype=float)
        assert sc.n_spatial_orbitals == 6
        assert float(np.sum(sc_occs)) == pytest.approx(n_e, abs=1e-10)


def test_dlpno_mp2_pipek_mezey_feeds_vqe_and_adapt_vqe_on_h2o():
    """End-to-end NAO (RI-LVL) -> DLPNO-MP2 (Pipek-Mezey, max_qubits=8) -> VQE & ADAPT-VQE."""
    h2o = Atoms("OH2", positions=[[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    spec = {
        "method": "dlpno-mp2",
        "frozen": "auto",
        "max_qubits": 8,
        "localization": "pipek-mezey",
        "t_cut_pno": 1e-7,
        "t_cut_pairs": 1e-5,
    }
    energies = {}
    for method, extra in [
        ("vqe", {"ansatz": "uccsd", "max_iterations": 30}),
        ("adapt-vqe", {"max_iterations": 5}),
    ]:
        mol = h2o.copy()
        mol.calc = Mandacaru(
            method=method,
            basis={"name": "NAO", "size": "DZP"},
            two_body={"method": "ri-lvl"},
            active_space=spec,
            trace=False,
            parallelization={"threads": 2},
            txt=None,
            **extra,
        )
        energies[method] = float(mol.get_potential_energy())
    assert energies["adapt-vqe"] == pytest.approx(energies["vqe"], abs=1e-3)
