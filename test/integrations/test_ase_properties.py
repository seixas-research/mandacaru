"""The tetrahedron density of states of a DFT crystal through the ASE views.

The numerical gates of the method (analytic free-electron and tight-binding densities, the
projection sum) are in ``crates/mandacaru-core/tests/tetrahedron.rs``; here the calculator hands
it a crystal's bands on the full mesh.
"""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native


@pytest.fixture(scope="module")
def crystal():
    from mandacaru.pseudopotentials.paw import get_paw

    try:
        get_paw("H", paw_dataset="lda-sr")
    except FileNotFoundError:
        pytest.skip("the lda-sr PAW-LCAO set is not installed")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.75, 0, 0]], cell=np.diag([2.0, 5.0, 5.0]),
                  pbc=True)
    atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.3, kpts={"size": (4, 1, 1), "gamma": True},
                           trace=False)
    atoms.get_potential_energy()
    return atoms


def test_the_tetrahedron_density_holds_every_band(crystal):
    calc = crystal.calc
    axis = np.linspace(-30.0, 60.0, 90001)
    energies, dos = calc.dos(energies=axis, kpts=(16, 1, 1), integration="tetrahedron")
    # Two bands, two spins; the 1-D steps leave 1e-3 to a trapezoid rule on a 1 meV axis.
    assert np.trapezoid(dos, energies) == pytest.approx(2 * calc.get_number_of_bands(), abs=2e-3)
    assert np.all(dos >= 0)


def test_the_projected_tetrahedron_density_adds_up_to_the_total(crystal):
    calc = crystal.calc
    axis = np.linspace(-30.0, 60.0, 2001)
    _, dos = calc.dos(energies=axis, integration="tetrahedron")
    _, pdos = calc.pdos(energies=axis, integration="tetrahedron")
    assert sorted(pdos) == [(0, 0), (1, 0)]
    assert np.allclose(sum(pdos.values()), dos, atol=1e-12)


def test_the_irreducible_zone_density_follows_the_whole_mesh_and_unmet_requests_raise(crystal):
    calc = crystal.calc
    axis = np.linspace(-30.0, 60.0, 2001)
    request = {"energies": axis, "kpts": (8, 1, 1), "integration": "tetrahedron"}
    _, whole = calc.dos(**request)
    _, zone = calc.dos(irreducible=True, **request)
    # The stars are diagonalized once: the miss is the round-off of independent diagonalizations.
    assert np.allclose(zone, whole, rtol=0, atol=1e-8 * whole.max())
    _, pdos_whole = calc.pdos(**request)
    _, pdos_zone = calc.pdos(irreducible=True, **request)
    assert sorted(pdos_zone) == sorted(pdos_whole)
    for shell, values in pdos_whole.items():
        assert np.allclose(pdos_zone[shell], values, rtol=0, atol=1e-8 * whole.max())
    with pytest.raises(ValueError, match="irreducible"):
        calc.dos(irreducible=True)
    atoms = crystal.copy()
    atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3,
                           kpts={"size": (4, 1, 1), "gamma": True}, symmetry=False, trace=False)
    atoms.get_potential_energy()
    with pytest.raises(NotImplementedError, match="symmetry operations"):
        atoms.calc.dos(irreducible=True, **request)


def test_a_density_asked_again_is_the_one_a_fresh_calculation_gives_to_the_bit(crystal):
    # The bands of a list of points are kept for the next call that asks for it (a density, the
    # projected one, the zone's): what comes back is what a calculation that has not been asked
    # before forms, whichever call came first.
    axis = np.linspace(-30.0, 60.0, 2001)
    request = {"energies": axis, "kpts": (8, 1, 1), "integration": "tetrahedron"}

    def solved():
        atoms = crystal.copy()
        atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"},
                               grid_spacing=0.3, kpts={"size": (4, 1, 1), "gamma": True}, trace=False)
        atoms.get_potential_energy()
        return atoms.calc

    first = solved()
    _, dos = first.dos(**request)
    _, pdos = first.pdos(**request)
    _, again = first.dos(**request)
    _, zone = first.dos(irreducible=True, **request)
    _, zone_again = first.dos(irreducible=True, **request)
    assert np.array_equal(dos, again)
    assert np.array_equal(zone, zone_again)
    second = solved()
    _, pdos_first = second.pdos(**request)
    _, zone_first = second.dos(irreducible=True, **request)
    _, dos_second = second.dos(**request)
    assert np.array_equal(dos, dos_second)
    assert np.array_equal(zone, zone_first)
    assert sorted(pdos) == sorted(pdos_first)
    for shell, values in pdos.items():
        assert np.array_equal(values, pdos_first[shell])


def test_the_zone_of_the_calculations_own_mesh_is_the_whole_mesh_density(crystal):
    # The zone of the calculation's own kpts is the list its SCF formed, so that call reads the
    # SCF's points instead of forming them: asked first, asked after the whole mesh, or asked
    # twice, it is the same numbers to the last bit, and it is the whole mesh's density to the
    # round-off of the tetrahedron formula.
    axis = np.linspace(-30.0, 60.0, 2001)
    request = {"energies": axis, "kpts": (4, 1, 1), "integration": "tetrahedron"}

    def solved():
        atoms = crystal.copy()
        atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "SZ"},
                               grid_spacing=0.3, kpts={"size": (4, 1, 1), "gamma": True}, trace=False)
        atoms.get_potential_energy()
        return atoms.calc

    first = solved()
    _, zone = first.dos(irreducible=True, **request)
    _, zone_again = first.dos(irreducible=True, **request)
    _, whole = first.dos(**request)
    second = solved()
    _, whole_first = second.dos(**request)
    _, zone_after = second.dos(irreducible=True, **request)
    assert np.array_equal(zone, zone_again)
    assert np.array_equal(zone, zone_after)
    assert np.array_equal(whole, whole_first)
    assert np.allclose(zone, whole, rtol=0, atol=1e-8 * whole.max())
    shells = first.pdos(irreducible=True, **request)[1]
    assert sorted(shells) == sorted(second.pdos(**request)[1])


def test_bad_integration_requests_raise(crystal):
    calc = crystal.calc
    with pytest.raises(ValueError, match="integration"):
        calc.dos(integration="simpson")
    with pytest.raises(ValueError, match="Gamma-centered"):
        calc.dos(kpts={"size": (4, 1, 1), "gamma": False}, integration="tetrahedron")


@pytest.mark.parametrize("width", [0.0, -0.1, float("nan"), float("inf")])
def test_the_gaussian_density_refuses_a_width_that_is_not_positive_and_finite(width):
    # The native broadening is the one place that refuses it (the width rule is shared with the
    # axis a density is drawn on).
    with pytest.raises(ValueError, match="DOS width"):
        _native.Context(threads=1).density_of_states(
            np.zeros((1, 1, 1)), None, np.linspace(-1.0, 1.0, 5), width_ha=width, spinor=False)


@pytest.mark.parametrize("width", [float("nan"), float("inf")])
def test_the_dos_route_checks_the_width_before_it_builds_the_axis(crystal, width):
    # With no `energies` the axis is built from the width, so the width is the first thing
    # checked, whichever route asks.
    with pytest.raises(ValueError, match="DOS width"):
        crystal.calc.dos(width=width)
    with pytest.raises(ValueError, match="DOS width"):
        crystal.calc.dos(width=width, energies=np.linspace(-1.0, 1.0, 5))


def test_the_dos_route_returns_the_axis_it_is_given_and_builds_one_without(crystal):
    # A valid width with `energies` returns that axis (an ndarray crosses into Rust and back);
    # without them the axis spans the bands by eight widths on each side, so the density is
    # nothing at both ends.
    given = np.linspace(-30.0, 60.0, 11)
    axis, values = crystal.calc.dos(width=0.2, energies=given)
    assert np.array_equal(axis, given) and values.shape == given.shape
    built, density = crystal.calc.dos(width=0.2, npoints=7)
    assert built.shape == (7,) and np.all(np.diff(built) > 0)
    assert density[0] < 1e-10 and density[-1] < 1e-10


def test_a_polar_molecule_has_its_dipole_moment_and_a_crystal_raises(crystal):
    """``get_dipole_moment`` of LiH (PAW-LCAO DZP, LDA): along the bond, from H to Li
    (Li+ H-), unchanged by a rigid translation of the neutral molecule to the grid's
    egg-box level. An ASE property stays in e Angstrom with ``atomic_units=True``; the result's
    reference gives it in e Bohr. A crystal raises."""
    def lithium_hydride(**options):
        atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 1.6]], cell=[6, 6, 6])
        atoms.center()
        atoms.calc = Mandacaru(method="dft", basis={"name": "PAW-LCAO", "size": "DZP"},
                               grid_spacing=0.3, trace=False, **options)
        return atoms

    atoms = lithium_hydride()
    moment = atoms.get_dipole_moment()
    assert moment.shape == (3,)
    assert moment[2] < -0.5 and max(abs(moment[0]), abs(moment[1])) < 1e-3 * abs(moment[2])
    atoms.positions += [0.4, -0.3, 0.2]
    assert np.allclose(atoms.get_dipole_moment(), moment, atol=1e-2 * abs(moment[2]))
    atomic = lithium_hydride(atomic_units=True)
    assert np.allclose(atomic.get_dipole_moment(), moment, rtol=1e-9, atol=1e-12)
    in_bohr = atomic.calc.result.reference.dipole_moment(atomic_units=True)
    assert np.allclose(in_bohr * 0.529177210903, moment, rtol=1e-9, atol=1e-12)
    with pytest.raises(NotImplementedError, match="get_polarization"):
        crystal.calc.get_dipole_moment()


def test_ase_get_charges_and_get_magnetic_moments(crystal):
    # Spin-unpolarized crystal: zero magnetic moments, charges sum to 0.
    assert np.allclose(crystal.get_magnetic_moments(), 0.0, atol=1e-12)
    charges = crystal.get_charges()
    assert charges.shape == (len(crystal),)
    assert np.allclose(charges, crystal.calc.get_partial_charges("bader"))
    assert np.isclose(charges.sum(), 0.0, atol=1e-5)

    # Spin-unpolarized closed-shell molecule: zero magnetic moments.
    h2 = Atoms("H2", positions=[[0, 0, -0.37], [0, 0, 0.37]], cell=[6.0, 6.0, 6.0])
    h2.center()
    h2.calc = Mandacaru(method="dft", xc="lda", basis={"name": "NAO-AE", "size": "SZ"}, trace=False)
    h2.get_potential_energy()
    assert np.allclose(h2.get_magnetic_moments(), 0.0, atol=1e-12)
    assert np.allclose(h2.get_charges(), h2.calc.get_partial_charges("bader"))

    # Spin-polarized triplet O2 molecule: per-atom moments sum to total spin moment (2.0).
    o2 = Atoms("O2", positions=[[0, 0, -0.6], [0, 0, 0.6]], cell=[6.0, 6.0, 7.0])
    o2.center()
    o2.set_initial_magnetic_moments([1.0, 1.0])
    o2.calc = Mandacaru(method="dft", xc="lda", basis={"name": "NAO-AE", "size": "SZ"},
                        grid_spacing=0.2, spin=True, trace=False)
    o2.get_potential_energy()
    m_o2 = o2.get_magnetic_moments()
    assert m_o2.shape == (2,)
    # The moments are sampled on the uniform grid, which does not resolve the O core exactly.
    assert np.isclose(m_o2.sum(), 2.0, atol=3e-2)
    assert np.allclose(m_o2[0], m_o2[1], atol=1e-2)

    # Spinor molecule: noncollinear moment vectors give per-atom moments (H2+ sums to 1.0).
    h2_sp = Atoms("H2", positions=[[0, 0, -0.37], [0, 0, 0.37]], cell=[6.0, 6.0, 6.0])
    h2_sp.center()
    h2_sp.set_initial_magnetic_moments([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]])
    h2_sp.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.35, charge=1, trace=False)
    h2_sp.get_potential_energy()
    m_sp = h2_sp.get_magnetic_moments()
    assert m_sp.shape == (2,)
    assert np.isclose(m_sp.sum(), 1.0, atol=1e-2)
    assert np.allclose(m_sp[0], m_sp[1], atol=1e-2)


def test_tetrahedron_scf_matches_low_temperature_fermi_dirac():
    from ase.build import bulk
    from mandacaru.pseudopotentials.paw import get_paw

    try:
        get_paw("Si", paw_dataset="lda-sr")
    except FileNotFoundError:
        pytest.skip("the lda-sr PAW-LCAO set is not installed")
    si = bulk("Si", "diamond", a=5.43)
    si_tet = si.copy()
    si_tet.calc = Mandacaru(
        method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.4, kpts={"size": (2, 2, 2), "gamma": True},
        smearing={"method": "tetrahedron"}, trace=False,
    )
    e_tet = si_tet.get_potential_energy()
    si_fd = si.copy()
    si_fd.calc = Mandacaru(
        method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
        grid_spacing=0.4, kpts={"size": (2, 2, 2), "gamma": True},
        smearing={"method": "fermi-dirac", "width": 0.01}, trace=False,
    )
    e_fd = si_fd.get_potential_energy()
    assert abs(e_tet - e_fd) < 1e-4


def test_set_applies_validated_options_and_the_next_calculation_uses_them():
    """``calc.set`` validates as the constructor does, applies the option and resets the results:
    the next energy is the one of a calculator built with the new option, never the old result."""
    def hydrogen(size):
        atoms = Atoms("H2", positions=[[3, 3, 2.63], [3, 3, 3.37]], cell=[6.0, 6.0, 6.0])
        atoms.calc = Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": size}, trace=False)
        return atoms
    atoms = hydrogen("SZ")
    before = atoms.get_potential_energy()
    finer = {"name": "NAO-AE", "size": "DZ"}
    changed = atoms.calc.set(basis=finer)
    assert changed == {"basis": finer} and atoms.calc.results == {}
    after = atoms.get_potential_energy()
    assert after == pytest.approx(hydrogen("DZ").get_potential_energy(), abs=1e-9)
    assert after < before - 1e-6, "the larger basis must lower the Hartree-Fock energy"
    # A refused change leaves the calculator and its result as they were.
    with pytest.raises(TypeError, match="bogus"):
        atoms.calc.set(bogus=1)
    with pytest.raises(ValueError):
        atoms.calc.set(method="not-a-method")
    assert atoms.get_potential_energy() == after
    assert atoms.calc.set() == {}
