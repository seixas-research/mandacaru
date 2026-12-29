"""The kinetic energy density and the electron localization function of a molecular state.

The numbers (positivity, the von Weizsaecker bound, the integral against the kinetic matrix,
rotation and thread invariance) are gated in
``crates/mandacaru-core/tests/molecular/molecular_kinetic_field.rs``; here the calculator hands
the orbitals over and returns grid-shaped arrays, cube files and refusals, and
``Atoms.get_kinetic_energy_density`` and ``Atoms.get_elf`` delegate to it while ASE's own
``Atoms.get_kinetic_energy`` (the nuclear kinetic energy) stays untouched.
"""

from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.calculators.emt import EMT
from ase.io.cube import read_cube_data
from ase.units import kB
import numpy as np
import pytest

from mandacaru import Mandacaru
from mandacaru.integrations import orbital_fields


def h2():
    return Atoms("H2", positions=[[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]], cell=[5] * 3)


@pytest.fixture(scope="module")
def atoms():
    molecule = h2()
    calc = Mandacaru(method="dft", atoms=molecule, xc="pbe", basis={"name": "NAO-AE", "size": "SZ"},
                     grid_spacing=0.5, trace=False, parallelization={"threads": 1})
    molecule.get_potential_energy()
    yield molecule
    calc.close()


def test_the_getters_return_the_fields_on_the_grid_of_the_density(atoms):
    calc = atoms.calc
    density = calc.volumetric_field("density")
    tau = calc.get_kinetic_energy_density()
    elf = calc.get_elf()
    assert tau.shape == elf.shape == density.data.shape
    assert np.all(np.isfinite(tau)) and np.all(tau >= 0)
    assert np.all(np.isfinite(elf)) and np.all((elf >= 0) & (elf <= 1))
    # One spatial orbital fills H2: the ELF is one wherever there is density to speak of.
    assert elf.max() > 1 - 1e-8


def test_the_field_carries_its_units_and_a_kinetic_energy_of_the_size_of_h2(atoms):
    calc = atoms.calc
    field = calc.volumetric_field("kinetic_energy_density")
    assert field.units == "Ha/Bohr^3"
    assert calc.volumetric_field("density").units == "e/Bohr^3"
    assert field.n_electrons == pytest.approx(2.0, abs=1e-10)
    # The converged kinetic energy of H2 is about 1.17 Ha (the virial theorem, T = -E); a minimal
    # basis sampled on this coarse 0.5 Angstrom grid gives less. This is only a size check: the
    # exact comparison with the kinetic matrix is the Rust test's.
    assert 0.5 < field.integral < 1.5


def test_the_integral_of_an_elf_is_not_a_quantity(atoms):
    elf = atoms.calc.volumetric_field("elf")
    assert elf.units == "dimensionless"
    assert np.isnan(elf.integral)
    assert np.isfinite(elf.norm)


def test_options_that_select_orbitals_are_refused_not_ignored(atoms):
    for quantity in ("kinetic_energy_density", "elf"):
        with pytest.raises(ValueError, match="index"):
            atoms.calc.volumetric_field(quantity, index=1)
        with pytest.raises(ValueError, match="component"):
            atoms.calc.volumetric_field(quantity, component="imag")


def test_a_finer_grid_is_sampled_from_the_same_orbitals(atoms):
    coarse = atoms.calc.get_elf()
    # The default output grid of NAO-AE is 0.2 Angstrom, whatever the constructor was given.
    fine = atoms.calc.get_elf(grid_spacing=0.12)
    assert fine.size > coarse.size
    assert np.all((fine >= 0) & (fine <= 1))


def test_write_cube_writes_the_elf_and_the_kinetic_energy_density(atoms, tmp_path):
    calc = atoms.calc
    for quantity, expected in (("elf", calc.get_elf()), ("kinetic_energy_density", calc.get_kinetic_energy_density())):
        path = tmp_path / f"{quantity}.cube"
        assert calc.write_cube(path, quantity=quantity) == str(path)
        data, molecule = read_cube_data(path)
        assert data.shape == expected.shape
        assert np.allclose(data, expected, atol=1e-6)
        assert len(molecule) == 2


def test_a_correlated_method_raises_naming_the_mean_field_methods():
    molecule = h2()
    calc = Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"}, trace=False, atoms=molecule)
    molecule.get_potential_energy()
    with pytest.raises(ValueError, match='method="dft"'):
        calc.get_elf()
    with pytest.raises(ValueError, match='method="dft"'):
        calc.write_cube("unused.cube", quantity="kinetic_energy_density")
    calc.close()


def require_paw_hydrogen():
    from mandacaru.pseudopotentials.paw import get_paw

    try:
        get_paw("H", paw_dataset="lda-sr")
    except FileNotFoundError:
        pytest.skip("the lda-sr PAW-LCAO set is not installed")


def test_a_two_component_reference_raises_not_implemented():
    molecule = h2()
    calc = Mandacaru(method="ghf", grid_spacing=0.5, trace=False, atoms=molecule,
                     parallelization={"threads": 1})
    molecule.get_potential_energy()
    for name in orbital_fields.METHODS:
        with pytest.raises(NotImplementedError, match="two-component"):
            getattr(molecule, name)()
    calc.close()


def test_paw_lcao_fields_are_those_of_the_smooth_orbitals():
    require_paw_hydrogen()
    molecule = h2()
    calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"}, atoms=molecule,
                     grid_spacing=0.4, trace=False, parallelization={"threads": 1})
    molecule.get_potential_energy()
    tau = calc.volumetric_field("kinetic_energy_density")
    elf = calc.get_elf()
    density = calc.volumetric_field("density")
    assert np.all(tau.data >= 0) and tau.integral > 0
    assert np.all((elf >= 0) & (elf <= 1))
    # The smooth density and the PAW augmentation together hold the two valence electrons.
    assert density.augmentation_charge > 0
    assert density.integral < 2.0
    assert density.integral + density.augmentation_charge == pytest.approx(2.0, abs=1e-6)
    calc.close()


def test_a_crystal_raises_not_implemented_naming_its_volumetric_field():
    require_paw_hydrogen()
    crystal = Atoms("H2", positions=[[0, 0, 0], [0.75, 0, 0]], cell=np.diag([2.0, 5.0, 5.0]), pbc=True)
    calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
                     kpts={"size": (2, 1, 1), "gamma": True}, trace=False, atoms=crystal)
    crystal.get_potential_energy()
    with pytest.raises(NotImplementedError, match="volumetric field of a crystal"):
        crystal.get_elf()
    calc.close()


def test_the_atoms_methods_return_what_the_calculator_returns(atoms):
    assert np.array_equal(atoms.get_kinetic_energy_density(), atoms.calc.get_kinetic_energy_density())
    assert np.array_equal(atoms.get_elf(), atoms.calc.get_elf())
    # Every option goes through to the calculator.
    assert atoms.get_elf(grid_spacing=0.4).shape == atoms.calc.get_elf(grid_spacing=0.4).shape


def test_without_a_calculator_the_atoms_methods_raise_as_ase_does():
    bare = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    for name in orbital_fields.METHODS:
        with pytest.raises(RuntimeError, match="Atoms object has no calculator."):
            getattr(bare, name)()


def test_a_calculator_without_the_method_raises_property_not_implemented():
    copper = Atoms("Cu", cell=[3.6] * 3, pbc=True)
    copper.calc = EMT()
    for name in orbital_fields.METHODS:
        with pytest.raises(PropertyNotImplementedError, match=name):
            getattr(copper, name)()


def test_the_nuclear_kinetic_energy_is_still_ases(atoms):
    assert Atoms.get_kinetic_energy.__module__ == "ase.atoms"
    atoms.set_momenta([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    expected = 0.5 * 3 * len(atoms) * kB * atoms.get_temperature()
    assert atoms.get_kinetic_energy() == pytest.approx(expected, rel=1e-12)
    assert atoms.get_kinetic_energy() > 0
    atoms.set_momenta(np.zeros((2, 3)))


def test_a_name_atoms_already_has_is_never_replaced_and_is_reported(monkeypatch):
    def own(self, **options):
        return "its own"

    monkeypatch.setattr(Atoms, "get_elf", own)
    with pytest.warns(RuntimeWarning, match=r"atoms\.calc\.get_elf\(atoms\)") as caught:
        orbital_fields.install()
    assert len(caught) == 1
    assert Atoms.get_elf is own


def test_installing_again_over_its_own_delegators_is_silent(recwarn):
    orbital_fields.install()
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
