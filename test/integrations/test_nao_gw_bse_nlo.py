"""End-to-end Python integration tests for periodic NAO G0W0, GW bands/DOS, BSE excitons
and optical spectra, periodic SHG, molecular NAO hyperpolarizability, and Track D ergonomics."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from mandacaru import Mandacaru
from mandacaru.utils.logging import parse_output


def _lif_primitive():
    a = 4.02
    h = 0.5 * a
    return Atoms(
        "LiF",
        positions=[[0.0, 0.0, 0.0], [h, h, h]],
        cell=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        pbc=True,
    )


def _zbn_primitive():
    a = 3.615
    h = 0.5 * a
    q = 0.25 * a
    return Atoms(
        "BN",
        positions=[[0.0, 0.0, 0.0], [q, q, q]],
        cell=[[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        pbc=True,
    )


def test_nao_periodic_gw_bands_dos_and_bse(tmp_path):
    """End-to-end NAO G0W0 -> GW bands/DOS -> GW+BSE excitons & dielectric function."""
    log_path = tmp_path / "lif_gw_bse.txt"
    atoms = _lif_primitive()
    # A 2x1x1 mesh: the self-energy cost grows with the square of the mesh, and the checks below
    # (the gap opens, the exciton is bound, the screening is positive) do not depend on it.
    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO", "size": "SZP", "integration_level": 0},
        kpts={"size": (2, 1, 1), "gamma": True},
        symmetry=False,
        smearing=("fermi-dirac", 0.0),
        txt=str(log_path),
    )
    try:
        atoms.calc = calc
        e_dft = atoms.get_potential_energy()
        assert np.isfinite(e_dft)

        # 1. G0W0 (reuses converged crystal_state, zero redundant SCF!)
        gw = calc.get_gw(bands=(3, 2))
        assert gw.ks_direct_gap > 2.0
        assert gw.qp_direct_gap > gw.ks_direct_gap, (
            f"G0W0 must open LDA gap: KS={gw.ks_direct_gap:.3f} eV, QP={gw.qp_direct_gap:.3f} eV"
        )
        assert gw.qp_indirect_gap > gw.ks_indirect_gap
        assert gw.qp_eigenvalues.ndim == 2

        # 2. GW bands & DOS
        gw_bands = calc.get_gw_bands(gw, path="GXL", npoints=12)
        assert gw_bands.qp_eigenvalues.shape[1] == 12
        assert gw_bands.direct_gap > 2.0

        grid = np.linspace(-15.0, 15.0, 41)
        gw_dos = calc.get_gw_dos(gw, grid, width=0.5)
        assert gw_dos.total_dos.shape == (1, 41)
        assert np.all(gw_dos.total_dos >= 0.0)
        assert gw_dos.total_dos.max() > 0.0

        # 3. GW+BSE excitons (TDA singlet & triplet)
        exc_s = calc.get_excitations(
            num_states=4,
            kernel="bse",
            approximation="tda",
            spin="singlet",
            bands=(3, 2),
            qp_eigenvalues=gw.qp_eigenvalues,
        )
        assert exc_s.binding[0] > 0.0, f"Expected bound exciton, got binding={exc_s.binding[0]}"
        assert exc_s.hermiticity < 1e-8

        exc_t = calc.get_excitations(
            num_states=4,
            kernel="bse",
            approximation="tda",
            spin="triplet",
            bands=(3, 2),
            qp_eigenvalues=gw.qp_eigenvalues,
        )
        assert exc_t.energies[0] <= exc_s.energies[0] + 1e-6

        # 4. BSE dielectric function
        freqs = np.linspace(1.0, 20.0, 25).tolist()
        diel = calc.get_dielectric_function(
            energies=freqs,
            damping=0.4,
            kernel="bse",
            bands=(3, 2),
            qp_eigenvalues=gw.qp_eigenvalues,
        )
        assert diel.epsilon.shape == (25,)
        assert np.all(diel.epsilon.imag >= -1e-8)
        assert diel.static_tensor[0, 0] > 1.0

        # 5. Volumetric density field on non-orthogonal FCC cell (column-stored step check!)
        vf = calc.volumetric_field("density", grid=(8, 8, 8))
        assert vf.data.shape == (8, 8, 8)
        assert np.isclose(vf.n_electrons, 12.0, atol=1e-6)
        assert np.isfinite(vf.integral) and vf.integral > 0.0
        # Verify step columns equal cell rows / 8 (fixes the row/col transpose bug!)
        cell_bohr = calc._geometry.native().cell_bohr
        expected_step = cell_bohr.T / 8.0
        assert np.allclose(vf.grid.step, expected_step, atol=1e-10)
        # A spacing gives the counts along the cell vectors: 2.85 A edges, 0.35 A step.
        spaced = calc.volumetric_field("density", grid_spacing=0.35)
        assert spaced.data.shape == (8, 8, 8) and np.array_equal(spaced.data, vf.data)
        with pytest.raises(ValueError, match="not both"):
            calc.volumetric_field("density", grid=(8, 8, 8), grid_spacing=0.35)
    finally:
        calc.close()

    parsed = parse_output(str(log_path))
    assert "g0w0_quasiparticle_energies" in parsed
    assert "dielectric_function" in parsed


def test_nao_periodic_shg_centrosymmetric_and_noncentrosymmetric(tmp_path):
    """SHG vanishes for centrosymmetric Si and respects Td symmetry for zincblende BN."""
    # 1. Centrosymmetric Si
    si = bulk("Si", "diamond", a=5.43)
    calc_si = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO", "size": "SZP", "integration_level": 0},
        kpts={"size": (2, 2, 2), "gamma": True},
        symmetry=False,
        smearing=("fermi-dirac", 0.0),
    )
    try:
        si.calc = calc_si
        si.get_potential_energy()
        shg_si = calc_si.get_shg(energies=[0.5, 1.0], damping=0.1)
        assert shg_si.centrosymmetric is True
        assert len(shg_si.independent_components) == 0
        assert np.allclose(shg_si.static_pm_per_v, 0.0)
    finally:
        calc_si.close()

    # 2. Non-centrosymmetric zincblende BN
    log_path = tmp_path / "zbn_shg.txt"
    zbn = _zbn_primitive()
    calc_bn = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO", "size": "SZP", "integration_level": 0},
        kpts={"size": (2, 2, 2), "gamma": True},
        symmetry=False,
        smearing=("fermi-dirac", 0.0),
        txt=str(log_path),
    )
    try:
        zbn.calc = calc_bn
        zbn.get_potential_energy()
        shg_bn = calc_bn.get_shg(energies=[0.5, 1.0], damping=0.1)
        assert shg_bn.centrosymmetric is False
        assert shg_bn.point_group_order == 24
        assert shg_bn.independent_components == ["xyz"]
        s = shg_bn.static_pm_per_v
        assert abs(s[0, 1, 2]) > 1e-4
        assert np.isclose(s[0, 1, 2], s[1, 2, 0], atol=1e-7)
        assert np.isclose(s[0, 1, 2], s[2, 0, 1], atol=1e-7)
        assert abs(s[0, 0, 0]) < 1e-7
    finally:
        calc_bn.close()

    parsed = parse_output(str(log_path))
    assert "second_harmonic_generation" in parsed


def test_nao_molecular_hyperpolarizability_and_zero_cell_ergonomics(tmp_path):
    """Molecular NAO works with zero-cell ase.build.molecule, computes alpha/beta,
    respects atoms.set_initial_charges(), and supports copy.deepcopy & pickle."""
    log_path = tmp_path / "co_nlo.txt"
    co = molecule("CO")  # Zero cell by default!
    assert not co.cell.any()

    calc = Mandacaru(
        method="dft",
        xc="lda",
        basis={"name": "NAO", "size": "SZ", "integration_level": 0},
        txt=str(log_path),
    )
    try:
        # deepcopy & pickle round-trip on Mandacaru calculator
        cloned = copy.deepcopy(calc)
        restored = pickle.loads(pickle.dumps(calc))
        assert cloned.method == calc.method and cloned.xc == calc.xc
        assert restored.method == calc.method and restored.xc == calc.xc
        cloned.close()
        restored.close()

        co.calc = calc
        e = co.get_potential_energy()
        assert np.isfinite(e)

        nlo = calc.get_hyperpolarizability(field_step=0.005, compute_gamma=False)
        assert nlo.alpha_iso_au > 1.0
        assert nlo.alpha_au.shape == (3, 3)
        assert nlo.beta_au.shape == (3, 3, 3)
        assert np.isfinite(nlo.beta_tot_au) and nlo.beta_tot_au > 0.0
    finally:
        calc.close()

    parsed = parse_output(str(log_path))
    assert "hyperpolarizability" in parsed

    # Verify ASE initial_charges hand-off and conflict detection
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
    h2.set_initial_charges([0.5, 0.5])  # H2+ (total charge +1)
    calc_q = Mandacaru(
        method="dft",
        xc="lda",
        spin=True,
        basis={"name": "NAO", "size": "SZ", "integration_level": 1},
    )
    try:
        h2.calc = calc_q
        e_plus = h2.get_potential_energy()
        assert np.isfinite(e_plus)
        assert calc_q._charge == pytest.approx(1.0)
    finally:
        calc_q.close()

    calc_conflict = Mandacaru(
        method="dft",
        xc="lda",
        charge=-1,
        basis={"name": "NAO", "size": "SZ", "integration_level": 1},
    )
    try:
        h2.calc = calc_conflict
        with pytest.raises(ValueError, match="initial_charges"):
            h2.get_potential_energy()
    finally:
        calc_conflict.close()
