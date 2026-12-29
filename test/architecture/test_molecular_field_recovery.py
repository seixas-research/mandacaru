"""Physical density and orbital contracts behind the ASE visualization views."""

from ase import Atoms
from ase.io.cube import read_cube_data
import numpy as np
import pytest

from mandacaru import Mandacaru, Viewer3D

# A basis integrated on the calculation's uniform grid, one orbital per H: the fields are sampled
# on that same grid, so their integrals are the orbital quadratures exactly. (All-electron
# orbitals are integrated on an atom-centered grid, and a uniform view of their nuclear cusp
# conserves charge only to the view's resolution.)
BASIS = "STO-3G"


def h2():
    return Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5] * 3)


def test_semilocal_fields_conserve_charge_and_do_not_construct_a_hamiltonian(tmp_path):
    atoms = h2()
    with Mandacaru(
        method="dft", atoms=atoms, xc="pbe", basis=BASIS, grid_spacing=0.5, parallelization={"threads": 1}
    ) as calc:
        atoms.get_potential_energy()
        natural = calc.natural_orbitals()
        assert natural.n_electrons == pytest.approx(2.0)
        assert np.allclose(natural.occupations, [2.0, 0.0], atol=1e-10)
        density = calc.volumetric_field()
        assert density.integral == pytest.approx(2.0, abs=1e-11)
        assert calc.volumetric_field("difference_density").norm < 1e-24
        assert calc.volumetric_field("natural_orbital", 0).norm == pytest.approx(
            1.0, abs=1e-11
        )
        assert not calc.integrals.has_eri and not calc.native_reference.has_model
        path = tmp_path / "density.cube"
        assert calc.write_cube(path) == str(path)
        data, recovered = read_cube_data(path)
        assert np.allclose(data, density.data, atol=1e-6)
        assert np.allclose(recovered.positions, atoms.positions, atol=1e-5)
        image = tmp_path / "orbital.png"
        Viewer3D(
            calc,
            quantity="natural_orbital",
            index=0,
            grid_spacing=0.4,
            mode="scatter",
            points=500,
        ).save(image)
        assert image.stat().st_size > 1000


def test_complex_rdm_and_frozen_core_use_the_correct_orbital_conjugation():
    atoms = h2()
    with Mandacaru(
        method="rhf", atoms=atoms, basis=BASIS, grid_spacing=0.5, parallelization={"threads": 1}
    ) as calc:
        atoms.get_potential_energy()
        c = np.array([1.0, 1j]) / np.sqrt(2.0)
        gamma = np.zeros((4, 4), dtype=complex)
        gamma[:2, :2] = np.outer(c.conj(), c)
        result = calc.native_reference.observables(gamma=gamma, active=[0, 1])
        assert np.allclose(result["occupations"], [1.0, 0.0], atol=1e-12)
        source = calc.native_reference.snapshot()["model_orbitals"]
        lowdin = calc.integrals.snapshot()["lowdin"]
        expected = lowdin @ source @ c
        actual = result["coefficients"][:, 0]
        assert np.allclose(
            np.outer(actual, actual.conj()),
            np.outer(expected, expected.conj()),
            atol=1e-12,
        )
        with pytest.raises(ValueError, match="orbital is complex"):
            calc.native_reference.observables(gamma=gamma, quantity="natural_orbital")
        amplitude = calc.native_reference.observables(
            gamma=gamma, quantity="natural_orbital", component="modulus"
        )
        assert amplitude["norm"] == pytest.approx(1.0, abs=1e-12)
        frozen = calc.native_reference.observables(
            gamma=np.zeros((2, 2), dtype=complex),
            active=[1],
            frozen=[0],
            quantity="density",
        )
        assert np.allclose(frozen["occupations"], [2.0, 0.0], atol=1e-12)
        assert frozen["integral"] == pytest.approx(2.0, abs=1e-12)


# (The run of ``examples/visualization/02_h2_stretched_cube_files.py`` and its cube checks, 11.7 s,
# was removed on 2026-12-07 for the test-time budget: ``scripts/check_examples.py`` runs the
# script, and the cube writer, the density integral and the difference density are checked above
# and in ``test_orbital_fields.py``.)
