"""``Mandacaru.get_gw``, ``get_gw_bands`` and ``get_gw_dos``: the G0W0 route of a converged
crystal. The physics (the quasiparticle gaps of Si, LiF and h-BN against experiment, the symmetry
reduction) is gated in ``crates/mandacaru-core/tests/periodic_response/periodic_gw_bse.rs``; here
the calculator finds the converged crystal, hands the options across and the views come back in
the user's units.

Bulk Si on a PAW-LCAO SZ basis, 2x2x2 Gamma-centered mesh (needs ``MANDACARU_PAW_PATH``).
"""

import numpy as np
import pytest
from ase.build import bulk

from mandacaru import Mandacaru
from mandacaru.utils import parse_output

HARTREE_EV = 27.211386245988


def silicon(tmp_path=None, **options):
    atoms = bulk("Si", "diamond", a=5.43)
    settings = dict(method="dft", xc="pbe", basis={"name": "PAW-LCAO", "size": "SZ"},
                    kpts={"size": (2, 2, 2), "gamma": True})
    settings.update(options)
    if tmp_path is not None:
        settings["txt"] = str(tmp_path / "run.log")
    atoms.calc = Mandacaru(**settings)
    return atoms


@pytest.fixture(scope="module")
def si(tmp_path_factory):
    atoms = silicon(tmp_path_factory.mktemp("gw"))
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def gw(si):
    return si.calc.get_gw(cutoff=1.8, bands=(4, 4))


def test_the_quasiparticle_gap_opens_above_the_kohn_sham_gap(gw):
    assert 0.0 < gw.ks_indirect_gap <= gw.ks_direct_gap
    assert gw.qp_direct_gap > gw.ks_direct_gap
    assert gw.qp_indirect_gap > gw.ks_indirect_gap
    assert gw.energy_unit == "eV" and gw.functional == "pbe"
    assert gw.qp_eigenvalues.shape == (gw.full_kpoints, 8)
    assert gw.symmetry and gw.ibz_kpoints < gw.full_kpoints
    assert gw.txt.startswith("[G0W0 QUASIPARTICLE ENERGIES]")


def test_the_symmetry_reduction_changes_the_cost_and_leaves_gamma_alone(si, gw):
    # The engine's own gate (periodic_gw_bse.rs): Gamma agrees to 1e-4 eV, the rest of the mesh
    # to the 0.05 eV of the mini-zone average of the q -> 0 head.
    plain = si.calc.get_gw(cutoff=1.8, bands=(4, 4), symmetry=False)
    assert plain.ibz_kpoints == plain.full_kpoints and gw.ibz_kpoints < gw.full_kpoints
    assert np.abs(plain.qp_eigenvalues[0] - gw.qp_eigenvalues[0]).max() < 1e-4
    assert np.abs(plain.qp_eigenvalues - gw.qp_eigenvalues).max() < 0.05
    assert plain.qp_indirect_gap == pytest.approx(gw.qp_indirect_gap, abs=0.05)


def test_hartree_units_are_the_same_numbers_in_the_other_unit(tmp_path):
    atoms = silicon(atomic_units=True)
    atoms.get_potential_energy()
    ha = atoms.calc.get_gw(cutoff=1.8 * 0.529177210903, bands=(4, 4))
    assert ha.energy_unit == "Ha"
    reference = silicon()
    reference.get_potential_energy()
    ev = reference.calc.get_gw(cutoff=1.8, bands=(4, 4))
    assert ha.qp_direct_gap * HARTREE_EV == pytest.approx(ev.qp_direct_gap, rel=1e-6)
    assert ha.qp_eigenvalues[0, 0] * HARTREE_EV == pytest.approx(ev.qp_eigenvalues[0, 0], rel=1e-6)


def test_the_run_log_has_a_quasiparticle_block(si, gw):
    block = parse_output(si.calc.txt)["steps"][-1]["g0w0_quasiparticle_energies"]
    assert float(block["qp_direct_gap"]) == pytest.approx(gw.qp_direct_gap, abs=1e-5)
    assert block["reference"] == "kohn-sham pbe"


def test_the_bands_pass_through_the_mesh_energies_and_keep_the_gap_open(si, gw):
    bands = si.calc.get_gw_bands(gw, path="GXLG", npoints=13)
    assert bands.kpoints.shape == (13, 3)
    assert bands.ks_eigenvalues.shape == bands.qp_eigenvalues.shape == (1, 13, 8)
    # Gamma is a mesh point: the interpolation reproduces the quasiparticle energies there.
    assert np.allclose(bands.qp_eigenvalues[0, 0], gw.qp_eigenvalues[0], atol=1e-6)
    assert bands.direct_gap > 0.0 and bands.indirect_gap <= bands.direct_gap
    assert bands.cbm - bands.vbm == pytest.approx(bands.indirect_gap, abs=1e-6)
    assert bands.csv.startswith("spin,k_index,kx,ky,kz,band,e_ks_ev,e_qp_ev")


def test_the_density_of_states_counts_every_electron_state(si, gw):
    energies = np.linspace(-30.0, 30.0, 1201)
    dos = si.calc.get_gw_dos(gw, energies, width=0.2)
    assert dos.total_dos.shape == (1, 1201) and dos.pdos.shape == (1201, 8)
    # Eight orbitals of two spins: the broadened levels integrate to sixteen states.
    assert np.trapezoid(dos.total_dos[0], dos.energies) == pytest.approx(16.0, abs=0.05)
    assert np.trapezoid(dos.pdos.sum(axis=1), dos.energies) == pytest.approx(16.0, abs=0.05)


def test_a_float32_calculation_runs_the_same_route_to_float32_accuracy(gw):
    atoms = silicon(precision="float32")
    atoms.get_potential_energy()
    single = atoms.calc.get_gw(cutoff=1.8, bands=(4, 4))
    assert single.qp_direct_gap == pytest.approx(gw.qp_direct_gap, abs=0.1)
    assert single.qp_indirect_gap > single.ks_indirect_gap


class TestTheRefusals:
    def test_a_quantum_method_has_no_mean_field_to_correct(self):
        with pytest.raises(ValueError, match="get_gw reads a mean-field state"):
            Mandacaru(method="adapt-vqe").get_gw()

    def test_an_unknown_solvent_mode_names_the_accepted_ones(self, si):
        with pytest.raises(ValueError, match="gs_only"):
            si.calc.get_gw(cutoff=1.8, solvent_optical_mode="bogus")

    def test_a_calculation_must_have_run_or_have_atoms(self):
        with pytest.raises(RuntimeError, match="before get_gw_bands"):
            Mandacaru(method="dft", xc="pbe").get_gw_bands(None)
