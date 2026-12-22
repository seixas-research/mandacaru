"""Linear response, rVV10 forces and the observables of the all-electron NAO basis
(``basis="NAO-AE"``, atom-centered grid): the Fock matrices of the response are those of the
atom-centered SCF, the kernels are read on the uniform grid. H2, tier 1, ``integration_level`` 0."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO-AE", "tier": 1, "integration_level": 0}


def hydrogen(xc="lda", precision="float64", distance=0.74):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[6, 6, 6])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, grid_spacing=0.3, basis=BASIS)
    return atoms


@pytest.fixture(scope="module")
def lda():
    return hydrogen().calc.get_excitations(2, approximation="casida")


def test_the_first_singlet_of_h2_sits_in_the_sigma_u_window_and_the_triplet_lies_below(lda):
    """The b 1Sigma_u+ state of H2 is at 12.75 eV; the tier-1 basis with the LDA kernel is within
    1.5 eV of it (PAW-LCAO DZP lies higher, 13.7 eV, for want of virtual functions)."""
    assert 11.5 < lda.energies[0] < 14.0
    triplet = hydrogen().calc.get_excitations(1, approximation="casida", spin="triplet")
    assert triplet.energies[0] < lda.energies[0] - 1.0


def test_a_global_hybrid_raises_the_first_singlet_over_its_semilocal_parent():
    pbe = hydrogen("pbe").calc.get_excitations(1, approximation="casida").energies[0]
    pbe0 = hydrogen("pbe0").calc.get_excitations(1, approximation="casida").energies[0]
    assert pbe0 > pbe + 0.1


def test_hse06_excitations_run_with_the_short_range_kernel_of_the_engine():
    lda = hydrogen("lda").calc.get_excitations(1, approximation="casida").energies[0]
    hse = hydrogen("hse06").calc.get_excitations(1, approximation="casida").energies[0]
    assert lda + 0.1 < hse < lda + 1.5


def test_float32_excitations_follow_float64(lda):
    f32 = hydrogen(precision="float32").calc.get_excitations(2, approximation="casida")
    assert np.abs(f32.energies - lda.energies).max() < 5e-3


def test_the_rvv10_force_restores_a_stretched_bond_in_both_precisions():
    f = {}
    for precision in ("float64", "float32"):
        atoms = hydrogen("pbe+rvv10", precision, distance=0.80)
        f[precision] = atoms.get_forces()[:, 2]
    assert f["float64"][0] > 0.5 and f["float64"][1] < -0.5
    assert abs(f["float64"][0] + f["float64"][1]) < 1e-6
    assert np.abs(f["float32"] - f["float64"]).max() < 1e-3


def test_the_dipole_of_a_polar_molecule_has_no_transverse_component():
    """The grid-sampled dipole of a molecule with a 1s core missed the cusp and pointed off the
    axis; on the atom-centered points a bond along z has a dipole along z only."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    dipole = atoms.get_dipole_moment()
    assert abs(dipole[0]) < 1e-3 and abs(dipole[1]) < 1e-3
    assert 1.0 < abs(dipole[2]) < 3.0


def test_the_hirshfeld_charges_of_lithium_hydride_conserve_charge_and_are_polar():
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    atoms.get_potential_energy()
    q = atoms.calc.get_partial_charges("hirshfeld")
    assert abs(q.sum()) < 1e-3
    assert q[0] > 0.1 and q[1] < -0.1


def test_the_bader_and_voronoi_populations_of_lithium_hydride_sum_to_the_electron_count():
    """The basins are traced on the uniform grid and each atom-centered point takes the basin of
    its voxel: the populations then conserve the four electrons and lithium is positive."""
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[7, 7, 7])
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, basis=BASIS)
    atoms.get_potential_energy()
    for method in ("bader", "voronoi"):
        q = atoms.calc.get_partial_charges(method)
        assert abs(q.sum()) < 1e-6, method
        assert q[0] > 0.05 and q[1] < -0.05, method
