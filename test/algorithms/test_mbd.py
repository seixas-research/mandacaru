"""End-to-end molecular and periodic crystal DFT+MBD@rsSCS regression tests."""

import os

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.units import HARTREE_TO_EV
from mandacaru.utils.logging import parse_output

pytestmark = pytest.mark.skipif(
    not os.environ.get("MANDACARU_PAW_PATH"),
    reason="MANDACARU_PAW_PATH is not set",
)

BASIS = {"name": "PAW-LCAO", "size": "SZ", "filter_cutoff": 200}
SCF_MOL = {"max_iterations": 120, "tolerance": 1e-8}
SCF_PER = {
    "max_iterations": 150,
    "tolerance": 1e-9,
    "density_tolerance": 1e-8,
    "mixing": 0.25,
    "history": 7,
    "width_ha": 0.1 / HARTREE_TO_EV,
}


def _n2():
    return Atoms(
        "N2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.12]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )


def _lih_crystal():
    return Atoms(
        "LiH",
        cell=[[4.1, 0.0, 0.0], [0.2, 4.0, 0.0], [0.1, 0.1, 3.9]],
        pbc=True,
        positions=[[0.0, 0.0, 0.0], [2.05, 2.0, 1.95]],
    )


class TestMolecularMbd:
    def test_n2_pbe_mbd_energy_forces_volume_ratios_and_run_log(self, tmp_path):
        mol_bare = _n2()
        mol_bare.calc = Mandacaru(
            method="dft",
            xc="pbe",
            basis=BASIS,
            grid_spacing=0.35,
            scf_options=SCF_MOL,
            trace=False,
        )
        e_bare = mol_bare.get_potential_energy()
        f_bare = mol_bare.get_forces()

        log_path = tmp_path / "n2_mbd.log"
        mol_mbd = _n2()
        mol_mbd.calc = Mandacaru(
            method="dft",
            xc="pbe",
            vdw="mbd",
            basis=BASIS,
            grid_spacing=0.35,
            scf_options=SCF_MOL,
            txt=str(log_path),
            trace=False,
        )
        e_mbd = mol_mbd.get_potential_energy()
        f_mbd = mol_mbd.get_forces()

        disp = mol_mbd.calc.result.dispersion
        assert disp is not None
        assert disp["method"] == "mbd"
        assert disp["beta"] == pytest.approx(0.83)
        assert disp["energy_ha"] < 0.0
        assert disp["energy_ev"] < 0.0
        assert e_mbd == pytest.approx(e_bare + disp["energy_ev"], abs=1e-10)
        assert np.allclose(f_mbd, f_bare + disp["forces_ev_angstrom"], atol=1e-10)

        vr = disp["volume_ratios"]
        assert len(vr) == 2
        assert np.all(np.isfinite(vr))
        assert np.all(vr > 0.2) and np.all(vr < 1.5)
        assert np.all(disp["screened_alpha_0"] > 0.0)
        assert np.all(disp["screened_c6"] > 0.0)
        assert disp["min_eigenvalue"] > 0.0
        assert disp["remapped_modes"] == 0

        parsed = parse_output(str(log_path))
        summary = parsed["summary"]
        assert summary["vdw"] == "mbd"
        assert float(summary["mbd_beta"]) == pytest.approx(0.83, abs=1e-4)
        assert float(summary["mbd_energy_eV"]) == pytest.approx(disp["energy_ev"], rel=1e-6)

    def test_n2_mbd_expansion_and_beta_override(self, tmp_path):
        log_path = tmp_path / "n2_exp4.log"
        mol = _n2()
        mol.calc = Mandacaru(
            method="dft",
            xc="lda",
            vdw="mbd",
            mbd_beta=0.90,
            mbd_expansion=4,
            basis=BASIS,
            grid_spacing=0.35,
            scf_options=SCF_MOL,
            txt=str(log_path),
            trace=False,
        )
        _ = mol.get_potential_energy()
        disp = mol.calc.result.dispersion
        assert disp["beta"] == pytest.approx(0.90)
        assert disp["expansion_order"] == 4
        bodies = disp["body_energies"]
        assert len(bodies) == 3
        assert np.sum(bodies) == pytest.approx(disp["energy_ha"], rel=1e-12)

        parsed = parse_output(str(log_path))
        summary = parsed["summary"]
        assert "mbd_2_body_eV" in summary
        assert "mbd_3_body_eV" in summary
        assert "mbd_4_body_eV" in summary

    def test_n2_r2scan_mbd_energy_and_forces(self, tmp_path):
        mol_bare = _n2()
        mol_bare.calc = Mandacaru(
            method="dft",
            xc="r2scan",
            basis=BASIS,
            grid_spacing=0.35,
            scf_options=SCF_MOL,
            trace=False,
        )
        e_bare = mol_bare.get_potential_energy()
        f_bare = mol_bare.get_forces()

        log_path = tmp_path / "n2_r2scan_mbd.log"
        mol_mbd = _n2()
        mol_mbd.calc = Mandacaru(
            method="dft",
            xc="r2scan",
            vdw="mbd",
            basis=BASIS,
            grid_spacing=0.35,
            scf_options=SCF_MOL,
            txt=str(log_path),
            trace=False,
        )
        e_mbd = mol_mbd.get_potential_energy()
        f_mbd = mol_mbd.get_forces()

        disp = mol_mbd.calc.result.dispersion
        assert disp is not None
        assert disp["method"] == "mbd"
        assert disp["beta"] == pytest.approx(1.0)
        assert disp["energy_ha"] < 0.0
        assert disp["energy_ev"] < 0.0
        assert e_mbd == pytest.approx(e_bare + disp["energy_ev"], abs=1e-10)
        assert np.allclose(f_mbd, f_bare + disp["forces_ev_angstrom"], atol=1e-10)

        parsed = parse_output(str(log_path))
        summary = parsed["summary"]
        assert summary["vdw"] == "mbd"
        assert float(summary["mbd_beta"]) == pytest.approx(1.0, abs=1e-4)

    def test_mbd_refusals(self):
        with pytest.raises(ValueError, match="rvv10"):
            Mandacaru(method="dft", xc="pbe+rvv10", vdw="mbd", basis=BASIS)
        with pytest.raises(NotImplementedError, match="mbd_beta"):
            Mandacaru(method="dft", xc="lda", vdw="mbd", basis=BASIS)


class TestPeriodicMbd:
    def test_lih_crystal_pbe_mbd_ibz_forces_and_stress(self):
        crys_bare = _lih_crystal()
        crys_bare.calc = Mandacaru(
            method="dft",
            xc="pbe",
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (2, 2, 2), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=True,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        e_bare = crys_bare.get_potential_energy()
        f_bare = crys_bare.get_forces()
        s_bare = crys_bare.get_stress()

        crys_mbd = _lih_crystal()
        crys_mbd.calc = Mandacaru(
            method="dft",
            xc="pbe",
            vdw="mbd",
            mbd_eigenvalue_remapping=True,
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (2, 2, 2), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=True,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        e_mbd = crys_mbd.get_potential_energy()
        f_mbd = crys_mbd.get_forces()
        s_mbd = crys_mbd.get_stress()

        disp = crys_mbd.calc.result.dispersion
        assert disp is not None
        assert disp["method"] == "mbd"
        assert disp["energy_ha"] < 0.0
        assert e_mbd == pytest.approx(e_bare + disp["energy_ev"], abs=1e-9)
        assert disp["stress_ha_bohr3"] is not None
        assert np.all(np.isfinite(f_mbd))
        assert np.all(np.isfinite(s_mbd))
        # MBD adds a nonzero stress contribution to the crystal stress
        assert not np.allclose(s_mbd, s_bare, atol=1e-8)
        assert not np.allclose(f_mbd, f_bare, atol=1e-8) or np.allclose(f_bare, 0.0, atol=1e-8)

    def test_crystal_mbd_gradients_false_allows_stress(self):
        crys = _lih_crystal()
        crys.calc = Mandacaru(
            method="dft",
            xc="pbe",
            vdw="mbd",
            mbd_gradients=False,
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (1, 1, 1), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=False,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        _ = crys.get_potential_energy()
        stress = crys.get_stress()
        assert stress.shape == (6,)
        assert np.all(np.isfinite(stress))

    def test_lih_crystal_r2scan_mbd_energy_and_stress(self):
        crys_bare = _lih_crystal()
        crys_bare.calc = Mandacaru(
            method="dft",
            xc="r2scan",
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (2, 2, 2), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=True,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        e_bare = crys_bare.get_potential_energy()
        s_bare = crys_bare.get_stress()

        crys_mbd = _lih_crystal()
        crys_mbd.calc = Mandacaru(
            method="dft",
            xc="r2scan",
            vdw="mbd",
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (2, 2, 2), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=True,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        e_mbd = crys_mbd.get_potential_energy()
        s_mbd = crys_mbd.get_stress()

        disp = crys_mbd.calc.result.dispersion
        assert disp is not None
        assert disp["method"] == "mbd"
        assert disp["beta"] == pytest.approx(1.0)
        assert disp["energy_ha"] < 0.0
        assert e_mbd == pytest.approx(e_bare + disp["energy_ev"], abs=1e-9)
        assert not np.allclose(s_mbd, s_bare, atol=1e-8)


class TestMbdNl:
    def test_n2_pbe_and_r2scan_mbd_nl_differ_from_rsscs(self, tmp_path):
        energies = {}
        for xc in ("pbe", "r2scan"):
            mol_nl = _n2()
            log_path = tmp_path / f"n2_{xc}_mbd_nl.log"
            mol_nl.calc = Mandacaru(
                method="dft",
                xc=xc,
                vdw="mbd-nl",
                basis=BASIS,
                grid_spacing=0.35,
                scf_options=SCF_MOL,
                txt=str(log_path),
                trace=False,
            )
            e_nl = mol_nl.get_potential_energy()
            f_nl = mol_nl.get_forces()
            disp_nl = mol_nl.calc.result.dispersion
            assert disp_nl is not None
            assert disp_nl["method"] == "mbd-nl"
            assert disp_nl["energy_ha"] < 0.0
            assert np.all(np.isfinite(f_nl))
            parsed = parse_output(str(log_path))
            assert parsed["summary"]["vdw"] == "mbd-nl"

            mol_rs = _n2()
            mol_rs.calc = Mandacaru(
                method="dft",
                xc=xc,
                vdw="mbd",
                basis=BASIS,
                grid_spacing=0.35,
                scf_options=SCF_MOL,
                trace=False,
            )
            _ = mol_rs.get_potential_energy()
            disp_rs = mol_rs.calc.result.dispersion
            assert disp_nl["energy_ha"] != pytest.approx(disp_rs["energy_ha"], abs=1e-6)
            energies[xc] = (e_nl, disp_nl["energy_ev"])
        assert energies["pbe"][1] < 0.0 and energies["r2scan"][1] < 0.0

    def test_lih_crystal_pbe_mbd_nl_energy_and_stress(self):
        crys = _lih_crystal()
        crys.calc = Mandacaru(
            method="dft",
            xc="pbe",
            vdw="mbd-nl",
            basis=BASIS,
            grid_spacing=0.45,
            kpts={"size": (2, 2, 2), "gamma": True},
            smearing={"method": "fermi-dirac", "width": 0.1},
            symmetry=True,
            periodic_scf_options=SCF_PER,
            trace=False,
        )
        e_nl = crys.get_potential_energy()
        s_nl = crys.get_stress()
        disp = crys.calc.result.dispersion
        assert disp is not None
        assert disp["method"] == "mbd-nl"
        assert disp["beta"] == pytest.approx(0.81)
        assert disp["energy_ha"] < 0.0
        assert np.isfinite(e_nl)
        assert np.all(np.isfinite(s_nl))

    def test_mbd_nl_compatibility_and_refusals(self):
        with pytest.raises(ValueError, match="rvv10"):
            Mandacaru(method="dft", xc="pbe+rvv10", vdw="mbd-nl", basis=BASIS)
        with pytest.raises(NotImplementedError, match="mbd_beta"):
            Mandacaru(method="dft", xc="rpbe", vdw="mbd-nl", basis=BASIS)
        calc = Mandacaru(method="dft", xc="pbe0", vdw="mbd-nl", basis=BASIS)
        assert calc.xc == "pbe0"
        assert calc._vdw == "mbd-nl"
