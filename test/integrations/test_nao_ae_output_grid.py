"""``NAO-AE`` ignores the constructor's ``grid_spacing``: its integrals are atom-centered, and a
uniform grid is formed only by the output method that asks for one, at its own ``grid_spacing``.
"""

from ase import Atoms
import numpy as np
import pytest

from mandacaru import Mandacaru

SPACINGS = (0.2, 0.45)


def water():
    return Atoms("OH2", positions=[[3.0, 3.0, 3.12], [3.0, 3.76, 2.52], [3.0, 2.24, 2.52]],
                 cell=[6.0] * 3)


def run(spacing, **options):
    atoms = water()
    atoms.calc = Mandacaru(method="dft", xc="pbe", basis={"name": "NAO-AE", "size": "SZ"},
                           grid_spacing=spacing, parallelization={"threads": 2}, **options)
    return atoms, atoms.get_potential_energy(), atoms.get_forces()


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    log = tmp_path_factory.mktemp("output_grid") / "water.txt"
    results = [run(SPACINGS[0], txt=str(log)), run(SPACINGS[1], trace=False)]
    yield results, log
    for atoms, _, _ in results:
        atoms.calc.close()


def test_energy_forces_and_charges_do_not_depend_on_the_constructor_spacing(runs):
    (first, second), log = runs
    assert first[1] == second[1]
    np.testing.assert_array_equal(first[2], second[2])
    for method in ("bader", "hirshfeld"):
        np.testing.assert_array_equal(first[0].calc.get_partial_charges(method),
                                      second[0].calc.get_partial_charges(method))
    assert "ignored (atom-centered integration)" in log.read_text()


def test_the_output_method_owns_its_grid_spacing(runs):
    (first, second), _ = runs
    calc = first[0].calc
    default = calc.volumetric_field("density")
    # The default grid is the same whatever the constructor was given.
    np.testing.assert_array_equal(default.data, second[0].calc.volumetric_field("density").data)
    coarse = calc.volumetric_field("density", grid_spacing=0.3)
    fine = calc.volumetric_field("density", grid_spacing=0.12)
    assert coarse.data.shape == (21, 21, 21)
    assert fine.data.shape == (51, 51, 51)
    assert default.data.shape == (31, 31, 31)
    # A uniform grid resolves the oxygen core cusp only so far: the electron count of the finest
    # grid is within a few percent of ten.
    assert fine.integral == pytest.approx(10.0, abs=0.4)
    elf = calc.get_elf(grid_spacing=0.3)
    assert elf.shape == coarse.data.shape
    assert elf.min() >= 0 and elf.max() <= 1
    with pytest.raises(ValueError, match="not both"):
        calc.volumetric_field("density", grid=calc.integrals.grid, grid_spacing=0.3)
