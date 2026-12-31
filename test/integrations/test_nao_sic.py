# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_sic.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Self-Interaction Correction (PZ-SIC) for all-electron ``NAO`` DFT (RKS and UKS):
1. Exact one-electron self-interaction cancellation on the H atom and H2+ dissociation curve
   (LDA, PBE, r2SCAN match exact UHF to numerical precision and eliminate delocalization error).
2. Pederson unitary convergence and Koopmans-like HOMO IP improvement on He, Ne, and H2O.
3. Global SIC scaling factor ``scale in [0, 1]``, Boys vs Pipek-Mezey initialization, RKS/UKS
   consistency, and clear rejection of unsupported routes."""

from __future__ import annotations

import pytest
from ase import Atoms
from ase.build import molecule

from mandacaru import Mandacaru

HA_TO_EV = 27.211386245988
BASIS = {"name": "NAO", "size": "DZP", "integration_level": 1, "reference_functional": "pbe"}
FAST_BASIS = {"name": "NAO", "size": "DZP", "integration_level": 0, "reference_functional": "pbe"}


@pytest.mark.parametrize("xc", ["lda", "pbe", "r2scan"])
def test_h_atom_exact_one_electron_cancellation(xc):
    h_hf = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    h_hf.set_initial_magnetic_moments([1.0])
    h_hf.calc = Mandacaru(method="uhf", basis=BASIS, parallelization={"threads": 2}, txt=None)
    e_hf = h_hf.get_potential_energy()

    h_sic = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    h_sic.set_initial_magnetic_moments([1.0])
    h_sic.calc = Mandacaru(
        method="dft", xc=xc, basis=BASIS, spin=True, sic=True,
        parallelization={"threads": 2}, txt=None,
    )
    e_sic = h_sic.get_potential_energy()
    info = h_sic.calc.native_reference.sic_info()
    assert info is not None
    assert info["converged"] is True
    assert info["method"] == "pz"
    assert abs(e_sic - e_hf) < 1e-4, f"{xc}: E_SIC={e_sic:.6f} vs E_HF={e_hf:.6f} eV"


def test_h2_plus_dissociation_curve_fixes_delocalization_error():
    """Plain PBE severely overbinds stretched H2+ (fractional-charge delocalization error);
    PZ-SIC cancels self-interaction identically and reproduces exact UHF across the curve."""
    for dist in (1.06, 2.5, 4.5):
        atoms_hf = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, dist]])
        atoms_hf.set_initial_magnetic_moments([0.5, 0.5])
        atoms_hf.calc = Mandacaru(
            method="uhf", charge=1, basis=BASIS, parallelization={"threads": 2}, txt=None,
        )
        e_hf = atoms_hf.get_potential_energy()

        atoms_pbe = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, dist]])
        atoms_pbe.set_initial_magnetic_moments([0.5, 0.5])
        atoms_pbe.calc = Mandacaru(
            method="dft", xc="pbe", charge=1, spin=True, basis=BASIS,
            parallelization={"threads": 2}, txt=None,
        )
        e_pbe = atoms_pbe.get_potential_energy()

        atoms_sic = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, dist]])
        atoms_sic.set_initial_magnetic_moments([0.5, 0.5])
        atoms_sic.calc = Mandacaru(
            method="dft", xc="pbe", charge=1, spin=True, basis=BASIS, sic="pz",
            parallelization={"threads": 2}, txt=None,
        )
        e_sic = atoms_sic.get_potential_energy()

        assert abs(e_sic - e_hf) < 2e-4, f"R={dist} A: E_SIC={e_sic:.6f} vs E_HF={e_hf:.6f}"
        if dist >= 4.0:
            # Plain PBE has > 1.5 eV self-interaction error at R = 4.5 A; PZ-SIC eliminates it.
            assert abs(e_pbe - e_hf) > 1.0


@pytest.mark.parametrize(
    "atoms_fn,exp_ip_ev",
    [
        (lambda: Atoms("He", positions=[[0.0, 0.0, 0.0]]), 24.59),
        (lambda: Atoms("Ne", positions=[[0.0, 0.0, 0.0]]), 21.56),
        (lambda: molecule("H2O"), 12.62),
    ],
)
def test_pederson_convergence_and_homo_ip_improvement(atoms_fn, exp_ip_ev):
    a_dft = atoms_fn()
    a_dft.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, parallelization={"threads": 2}, txt=None,
    )
    a_dft.get_potential_energy()
    n_occ = a_dft.calc.native_reference.num_particles[0]
    homo_dft_ev = float(a_dft.calc.native_reference.mo_energies[n_occ - 1]) * HA_TO_EV

    a_sic = atoms_fn()
    a_sic.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic=True,
        parallelization={"threads": 2}, txt=None,
    )
    a_sic.get_potential_energy()
    info = a_sic.calc.native_reference.sic_info()
    assert info is not None
    assert info["converged"] is True
    assert info["pederson_residual"] < 1e-5

    homo_sic_ev = info["homo_ha"] * HA_TO_EV
    # Koopmans-like IP = -epsilon_HOMO moves dramatically closer to experiment than plain PBE.
    err_dft = abs(-homo_dft_ev - exp_ip_ev)
    err_sic = abs(-homo_sic_ev - exp_ip_ev)
    assert err_sic < 0.5 * err_dft, (
        f"IP error did not improve enough: DFT={-homo_dft_ev:.2f} eV, SIC={-homo_sic_ev:.2f} eV, exp={exp_ip_ev:.2f} eV"
    )


def test_water_scale_rks_uks_and_boys_localization():
    w_dft = molecule("H2O")
    w_dft.calc = Mandacaru(method="dft", xc="pbe", basis=FAST_BASIS, parallelization={"threads": 2}, txt=None)
    e_dft = w_dft.get_potential_energy()

    # scale=0.0 reproduces plain DFT exactly.
    w_zero = molecule("H2O")
    w_zero.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic={"method": "pz", "scale": 0.0},
        parallelization={"threads": 2}, txt=None,
    )
    assert w_zero.get_potential_energy() == pytest.approx(e_dft, abs=1e-5)

    # Full PZ-SIC (RKS with Pipek-Mezey vs UKS vs Boys initializer) converge to the same minimum.
    w_rks = molecule("H2O")
    w_rks.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic={"method": "pz", "localization": "pipek-mezey"},
        parallelization={"threads": 2}, txt=None,
    )
    e_rks = w_rks.get_potential_energy()

    # Foster-Boys breaks the sigma/pi lone-pair symmetry saddle point and reaches the lower-energy
    # tetrahedral (sp^3 rabbit-ear) PZ-SIC global minimum on H2O.
    w_boys = molecule("H2O")
    w_boys.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic={"method": "pz", "localization": "boys"},
        parallelization={"threads": 2}, txt=None,
    )
    e_boys = w_boys.get_potential_energy()
    boys_info = w_boys.calc.native_reference.sic_info()
    assert boys_info["converged"] is True
    assert boys_info["pederson_residual"] < 1e-5
    assert e_boys < e_rks - 0.5

    w_uks = molecule("H2O")
    w_uks.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, unrestricted=True, sic="pz",
        parallelization={"threads": 2}, txt=None,
    )
    e_uks = w_uks.get_potential_energy()
    assert e_uks == pytest.approx(e_rks, abs=1e-4)

    # Scaled-down SIC (alpha=0.5) lies cleanly between plain DFT and full PZ-SIC.
    w_half = molecule("H2O")
    w_half.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic={"method": "pz", "scale": 0.5},
        parallelization={"threads": 2}, txt=None,
    )
    e_half = w_half.get_potential_energy()
    lo, hi = sorted((e_dft, e_rks))
    assert lo < e_half < hi


def test_sic_rejects_non_dft_and_hybrid_functionals():
    with pytest.raises(ValueError, match="sic"):
        Mandacaru(method="rhf", basis=FAST_BASIS, sic=True)

    w = molecule("H2O")
    w.calc = Mandacaru(method="dft", xc="pbe0", basis=FAST_BASIS, sic=True, txt=None)
    with pytest.raises(NotImplementedError, match="semilocal"):
        w.get_potential_energy()


# Vertical experimental ionization potentials (eV): H2O = 12.62 eV, CH4 = 14.35 eV.
@pytest.mark.parametrize("mol_name,exp_ip_ev", [("H2O", 12.62), ("CH4", 14.35)])
def test_flosic_converges_on_water_and_methane_and_improves_homo(mol_name, exp_ip_ev):
    a_dft = molecule(mol_name)
    a_dft.calc = Mandacaru(method="dft", xc="pbe", basis=FAST_BASIS, parallelization={"threads": 2}, txt=None)
    a_dft.get_potential_energy()
    n_occ = a_dft.calc.native_reference.num_particles[0]
    homo_dft_ev = float(a_dft.calc.native_reference.mo_energies[n_occ - 1]) * HA_TO_EV

    a_flo = molecule(mol_name)
    a_flo.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic="flo",
        parallelization={"threads": 2}, txt=None,
    )
    e_flo = a_flo.get_potential_energy()
    info = a_flo.calc.native_reference.sic_info()
    assert info is not None
    assert info["method"] == "flo"
    assert info["converged"] is True
    assert info["fod_gradient_norm"] <= 1e-4
    assert len(info["fods_angstrom"][0]) == n_occ

    # Compare against unconstrained Boys PZ-SIC: FLO-SIC is variational on the FLO submanifold
    # and should agree closely on 5-orbital tetrahedral H2O and CH4.
    a_pz = molecule(mol_name)
    a_pz.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic={"method": "pz", "localization": "boys"},
        parallelization={"threads": 2}, txt=None,
    )
    e_pz = a_pz.get_potential_energy()
    assert abs(e_flo - e_pz) < 0.05, f"{mol_name}: E_FLOSIC={e_flo:.5f} vs E_PZ(Boys)={e_pz:.5f} eV"

    homo_flo_ev = info["homo_ha"] * HA_TO_EV
    assert abs(-homo_flo_ev - exp_ip_ev) < 0.5 * abs(-homo_dft_ev - exp_ip_ev)


def test_flosic_fod_restart_fire_optimizer_and_size_extensivity():
    # 1. User-provided FOD restart reproduces the converged FLO-SIC energy identically.
    w1 = molecule("H2O")
    w1.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic="flo",
        parallelization={"threads": 2}, txt=None,
    )
    e1 = w1.get_potential_energy()
    fods_ang = w1.calc.native_reference.sic_info()["fods_angstrom"][0]

    w2 = molecule("H2O")
    w2.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS,
        sic={"method": "flo", "fods": fods_ang, "fod_optimizer": "fire"},
        parallelization={"threads": 2}, txt=None,
    )
    e2 = w2.get_potential_energy()
    assert e2 == pytest.approx(e1, abs=1e-4)

    # 2. Size-extensivity: E_FLOSIC(He...He at 10 A) == 2 * E_FLOSIC(He).
    he1 = Atoms("He", positions=[[0.0, 0.0, 0.0]])
    he1.calc = Mandacaru(method="dft", xc="pbe", basis=FAST_BASIS, sic="flo", parallelization={"threads": 2}, txt=None)
    e_he = he1.get_potential_energy()

    he2 = Atoms("He2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
    he2.calc = Mandacaru(method="dft", xc="pbe", basis=FAST_BASIS, sic="flo", parallelization={"threads": 2}, txt=None)
    e_he2 = he2.get_potential_energy()
    assert e_he2 == pytest.approx(2.0 * e_he, abs=1e-3)


def test_lsic_exact_one_electron_invariance_on_h2_plus():
    """For 1-electron systems z_sigma(r) == 1 everywhere, so LSIC preserves exact cancellation."""
    a_hf = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    a_hf.set_initial_magnetic_moments([0.5, 0.5])
    a_hf.calc = Mandacaru(method="uhf", charge=1, basis=BASIS, parallelization={"threads": 2}, txt=None)
    e_hf = a_hf.get_potential_energy()

    a_lsic = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    a_lsic.set_initial_magnetic_moments([0.5, 0.5])
    a_lsic.calc = Mandacaru(
        method="dft", xc="pbe", charge=1, spin=True, basis=BASIS, sic="lsic",
        parallelization={"threads": 2}, txt=None,
    )
    e_lsic = a_lsic.get_potential_energy()
    info = a_lsic.calc.native_reference.sic_info()
    assert info["lsic"] is True
    assert info["lsic_mode"] == "post-scf"
    assert info["lsic_mean_z"] == pytest.approx(1.0, abs=1e-12)
    assert abs(e_lsic - e_hf) < 2e-4


def test_lsic_modes_and_run_log_diagnostics(tmp_path):
    w_flo = molecule("H2O")
    w_flo.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic="flo",
        parallelization={"threads": 2}, txt=None,
    )
    w_flo.get_potential_energy()
    info_flo = w_flo.calc.native_reference.sic_info()

    log_path = tmp_path / "water_lsic.txt"
    w_lsic = molecule("H2O")
    w_lsic.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS, sic="lsic",
        parallelization={"threads": 2}, txt=str(log_path),
    )
    w_lsic.get_potential_energy()
    info_lsic = w_lsic.calc.native_reference.sic_info()
    assert info_lsic["lsic"] is True
    assert info_lsic["lsic_mode"] == "post-scf"
    assert 0.3 < info_lsic["lsic_mean_z"] < 0.99
    assert abs(info_lsic["sic_energy_ha"]) < abs(info_flo["sic_energy_ha"])

    # Verify SCF-mode LSIC also converges cleanly.
    w_scf = molecule("H2O")
    w_scf.calc = Mandacaru(
        method="dft", xc="pbe", basis=FAST_BASIS,
        sic={"method": "pz", "localization": "boys", "lsic_mode": "scf"},
        parallelization={"threads": 2}, txt=None,
    )
    w_scf.get_potential_energy()
    info_scf = w_scf.calc.native_reference.sic_info()
    assert info_scf["lsic"] is True
    assert info_scf["lsic_mode"] == "scf"
    assert 0.3 < info_scf["lsic_mean_z"] < 0.99

    # Verify Mandacaru run log reports the SIC block cleanly inside [SCF SUMMARY].
    log_text = log_path.read_text()
    for key in (
        "sic_method",
        "sic_dft_energy_eV",
        "sic_energy_eV",
        "sic_pederson_residual_Ha",
        "sic_fod_gradient_norm_Ha_Bohr",
        "sic_lsic_mean_z",
        "sic_homo_eV",
    ):
        assert key in log_text, f"missing {key!r} in run log"
