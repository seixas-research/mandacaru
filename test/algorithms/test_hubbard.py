"""The ``hubbard_u`` option of ``Mandacaru``: what is accepted, what is refused and when.

The option is read by the native engine (``models::hubbard_request``, ``periodic::hubbard_table``);
Python hands the mapping over as JSON text. Every refusal here is a ``ValueError`` or a
``NotImplementedError`` with the reason, raised before any SCF. The refusals that need only the
elements and their datasets are raised by the constructor when ``atoms`` is given; the rest at
the first calculation. The numbers of a DFT+U run are pinned in the Rust tests
(``crates/mandacaru-core/tests/``). Needs ``MANDACARU_PAW_PATH``.
"""

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from mandacaru import Mandacaru
from mandacaru.integrals import Grid
from mandacaru.units import HARTREE_TO_EV

SZ = {"name": "PAW-LCAO", "size": "SZ"}
NI_D = {"Ni": {"l": "d", "U": 3.0, "J": 0.0}}
CU_D = {"Cu": {"l": "d", "U": 4.0}}


def cuh(box=7.0):
    """CuH in a periodic cubic box of ``box`` A (Gamma only)."""
    atoms = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[box] * 3, pbc=True)
    atoms.center()
    return atoms


def single(symbol, moment=0.0):
    """One atom of ``symbol`` in a 7 A periodic box."""
    atom = Atoms(symbol, positions=[[0, 0, 0]], cell=[7.0] * 3, pbc=True)
    atom.center()
    atom.set_initial_magnetic_moments([moment])
    return atom


# --------------------------------------------------------------------------- #
# The mapping: shape, values, scope.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "spec, message",
    [
        ({}, "must map an element symbol"),
        ("Ni", "must map an element symbol"),
        ({"Xx": {"l": "d", "U": 1.0}}, "not an element symbol"),
        ({"X": {"l": "d", "U": 1.0}}, "not an element symbol"),
        ({"Ni": 6.0}, "needs the keys"),
        ({"Ni": {"U": 6.0}}, "needs the keys"),
        ({"Ni": {"l": "d"}}, "needs the keys"),
        ({"Ni": {"l": "d", "U": 6.0, "weight": 1}}, "needs the keys"),
        ({"Ni": {"l": "d", "U": 6.0, "form": "x"}}, "unknown Hubbard form"),
        ({"Ni": {"l": "d", "U": 6.0, "form": 1}}, "form must be a string"),
        ({"Ni": {"l": "g", "U": 6.0}}, "'s', 'p', 'd', or 'f'"),
        ({"Ni": {"l": 2, "U": 6.0}}, "'s', 'p', 'd', or 'f'"),
        ({"Ni": {"l": "d", "U": -1.0}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": True}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": float("nan")}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": float("inf")}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": "6"}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": 1.0, "J": -0.1}}, "finite number >= 0"),
        ({"Ni": {"l": "d", "U": 1.0, "J": 2.0}}, "exceeds U"),
    ],
)
def test_a_malformed_option_is_refused_at_construction(spec, message):
    with pytest.raises(ValueError, match=message):
        Mandacaru(method="dft", hubbard_u=spec, basis=SZ, trace=False)


def test_numpy_scalars_are_numbers_and_numpy_booleans_are_not():
    Mandacaru(
        method="dft",
        hubbard_u={"Ni": {"l": "d", "U": np.float32(3.0), "J": np.int64(0)}},
        basis=SZ,
        trace=False,
    )
    with pytest.raises(ValueError, match="finite number >= 0"):
        Mandacaru(method="dft", hubbard_u={"Ni": {"l": "d", "U": np.bool_(True)}}, trace=False)
    with pytest.raises(ValueError, match="must map an element symbol"):
        Mandacaru(method="dft", hubbard_u={("Ni",): {"l": "d", "U": 1.0}}, trace=False)


def test_combinations_the_engine_does_not_implement_are_refused_at_construction():
    # float32 DFT+U is supported
    Mandacaru(method="dft", precision="float32", hubbard_u=NI_D, basis=SZ, trace=False)
    # a geometry given with the calculator: a molecule with non-DFT method
    molecule = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[8.0] * 3)
    with pytest.raises(ValueError, match="does not use: hubbard_u"):
        Mandacaru(method="rhf", atoms=molecule, hubbard_u=CU_D, basis=SZ, trace=False)


@pytest.mark.parametrize("basis", ["HAO", "STO-3G"])
def test_a_basis_without_a_pseudopotential_is_refused_naming_the_option(basis):
    """The shell is a projection on a PAW partial wave: the message says which basis is needed."""
    with pytest.raises(ValueError, match=r"hubbard_u needs a PAW-LCAO or UPAW-LCAO basis"):
        Mandacaru(method="dft", basis=basis, hubbard_u=NI_D, trace=False)
    Mandacaru(method="dft", basis=SZ, hubbard_u=NI_D, trace=False)


# --------------------------------------------------------------------------- #
# The geometry: refused by the constructor when atoms are given, otherwise at the first run.
# --------------------------------------------------------------------------- #


def test_a_molecule_is_refused_for_non_dft():
    molecule = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[8.0] * 3)
    molecule.center()
    with pytest.raises(ValueError, match="does not use: hubbard_u"):
        Mandacaru(method="rhf", hubbard_u=CU_D, trace=False, basis=SZ)


def test_a_molecule_calculates_dft_plus_u():
    molecule = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[8.0] * 3)
    molecule.center()
    calc = Mandacaru(method="dft", xc="lda", hubbard_u=CU_D, trace=False, basis=SZ, grid_spacing=0.3)
    molecule.calc = calc
    energy = molecule.get_potential_energy()
    assert np.isfinite(energy)
    assert calc.result.hubbard_energy is not None
    assert calc.result.hubbard_energy > 0.0
    assert len(calc.result.hubbard) == 1
    shell = calc.result.hubbard[0]
    assert shell["symbol"] == "Cu"
    assert shell["l"] == "d"
    # Re-pinned 2026-11-16 (was 4.886 on the library before its regeneration, file format 3):
    # 4.84975 on mandacaru-paw 8a6e977, extension sha256 00e4d7ff.
    # 2026-12-22: 4.850 -> 4.642 with the default basis (energy_shift 0.02 eV, two semicore
    # zetas).  The earlier basis, written out, already gives 4.671 on the current library, so
    # 0.18 of the move is the library and 0.03 the basis; the d shell stays 93 percent full.
    assert np.allclose(shell["trace"], [4.642], atol=1e-2)


H_S = {"H": {"l": "s", "U": 2.0}}


def hybrid_h2(spec=H_S):
    """H2 (not periodic) on the screened hybrid, with the 1s shell of its hydrogens corrected.

    The carrier of the route is the cheapest shell the option takes: the same hybrid +U molecule
    of CuH (its 3d shell, grid 0.65) costs 2.7 s of SCF and 2.6 s of force against 0.3 s and
    0.3 s for this one (measured 2026-12-08); the d shell of the Dudarev and Liechtenstein forms
    stays on CuH in the tests of the semilocal +U route."""
    molecule = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5.0] * 3)
    molecule.center()
    molecule.calc = Mandacaru(
        method="dft", xc="hse06", hubbard_u=spec, trace=False, basis=SZ, grid_spacing=0.45
    )
    return molecule


@pytest.fixture(scope="module")
def hybrid_molecule():
    """One converged HSE06+U molecule for the tests below."""
    molecule = hybrid_h2()
    molecule.get_potential_energy()
    return molecule


def test_a_molecule_calculates_dft_plus_u_on_a_screened_hybrid(hybrid_molecule):
    """The scope of hubbard_u takes a hybrid for a molecule SCF: the correction adds to HSE06."""
    result = hybrid_molecule.calc.result
    assert result.hubbard_energy > 0.0
    assert result.hubbard[0]["symbol"] == "H"
    # A zero U is the plain HSE06 energy (the identity is pinned to the bit in Rust, gate (i)).
    inert, plain = hybrid_h2({"H": {"l": "s", "U": 0.0}}), hybrid_h2(None)
    assert inert.get_potential_energy() == plain.get_potential_energy()


def test_a_hybrid_molecule_with_hubbard_u_has_an_analytic_force(hybrid_molecule):
    """The scope of hubbard_u takes a hybrid for the molecular force: an analytic route, finite and
    of the right shape. The +U force is gated against a central difference for the semilocal
    molecule in Rust (``molecular_hubbard.rs::orthonormal_projector_filled_shell_parity_and_analytic_forces``;
    the spinor +U force there is a sanity check, ``molecular_hubbard.rs::spinor_molecule_dft_plus_u_scf_and_analytic_forces_are_finite_and_nonzero``);
    the screened-hybrid +U force has no Rust finite-difference gate."""
    forces = hybrid_molecule.get_forces()
    assert forces.shape == (2, 3)
    assert np.isfinite(forces).all()
    assert hybrid_molecule.calc.result.force_details["scheme"] == "analytic"


def test_the_hartree_kernel_runs_hubbard_u_in_real_time():
    """The Hartree kernel freezes every term but the Hartree potential at the ground state, the +U
    shell's included: a molecule with +U propagates under it, the norm of its orbitals held."""
    molecule = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[8.0] * 3)
    molecule.center()
    molecule.calc = Mandacaru(
        method="dft", xc="pbe", hubbard_u=CU_D, trace=False, basis=SZ, grid_spacing=0.4
    )
    run = molecule.calc.get_real_time(duration=0.1, time_step=0.004, kernel="hartree")  # the default basis is wider (W 10.1 Ha): 0.01 gives dt W 4.18, above the propagator's bound 4
    assert run.worst_norm_error < 1e-10
    assert np.isfinite(run.dipole).all() and len(run.dipole) > 1


def test_a_hybrid_molecule_with_hubbard_u_refuses_its_linear_response_by_name(hybrid_molecule):
    with pytest.raises(NotImplementedError, match=r"hybrid functional 'hse06'.*hubbard_response"):
        hybrid_molecule.calc.hubbard_response()


def hybrid_crystal(**options):
    """H2 in a 5 A periodic box on the screened hybrid with the 1s shell of its hydrogens
    corrected (Gamma only). The carrier is the cheapest shell the option takes (the CuH crystal of
    its 3d shell costs 5 s of setup against under 1 s here); the hydrogen shell leaves its
    sphere-fraction warning, which these tests do not assert."""
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5.0] * 3, pbc=True)
    atoms.center()
    options = {"symmetry": False, **options}
    atoms.calc = Mandacaru(
        method="dft", xc="hse06", hubbard_u=H_S, trace=False, basis=SZ, grid_spacing=0.5, **options
    )
    return atoms


@pytest.fixture(scope="module")
def hybrid_crystal_calculated():
    """One converged HSE06+U crystal for the tests below."""
    atoms = hybrid_crystal()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        atoms.get_potential_energy()
    return atoms


def test_a_crystal_calculates_dft_plus_u_on_a_screened_hybrid(hybrid_crystal_calculated):
    """The scope of hubbard_u takes a hybrid for a collinear crystal: the correction adds to HSE06.
    The gates of its value are in Rust (``periodic_hubbard_hybrid.rs``)."""
    result = hybrid_crystal_calculated.calc.result
    assert np.isfinite(hybrid_crystal_calculated.get_potential_energy())
    assert result.hubbard_energy > 0.0
    assert result.hubbard[0]["symbol"] == "H"


def test_a_hybrid_crystal_with_hubbard_u_refuses_its_linear_response_by_name(hybrid_crystal_calculated):
    with pytest.raises(NotImplementedError, match=r"hybrid functional 'hse06'.*hubbard_response"):
        hybrid_crystal_calculated.calc.hubbard_response()


# (HSE06+U with two spin channels, 9.5 s, was removed on 2026-12-07 for the test-time budget: the
# Rust setup of a polarized +U hybrid cell is in ``periodic_hubbard_hybrid.rs``, and the Python
# route of a hybrid crystal with ``hubbard_u`` is
# ``test_a_crystal_calculates_dft_plus_u_on_a_screened_hybrid``.)




def frozen_cuh(spec, shift=0.0, *, spin=False, basis=SZ):
    """CuH on a frozen 6 A grid, the H atom displaced by ``shift`` along z (A), for the
    force against its energy."""
    atoms = Atoms("CuH", positions=[[3.013, 2.979, 3.007], [3.013, 2.979, 4.467 + shift]], cell=[6.0] * 3)
    grid = Grid(center=[3.0] * 3, cell=np.eye(3) * 6.0, grid_spacing=0.3)
    options = {"spin": True} if spin else {}
    if spin:
        atoms.set_initial_magnetic_moments([2.0, 0.0])
    atoms.calc = Mandacaru(
        method="dft", xc="lda", basis=basis, grid=grid, grid_spacing=0.3, hubbard_u=spec,
        project_translation=False, trace=False,
        parallelization={"threads": 2}, **options,
    )
    return atoms


@pytest.mark.parametrize(
    "spec, spin",
    [
        pytest.param({"Cu": {"l": "d", "U": 4.0, "form": "dudarev"}}, False, id="dudarev"),
        pytest.param(
            {"Cu": {"l": "d", "U": 4.0, "J": 1.0, "form": "liechtenstein"}}, True, id="liechtenstein-spin-polarized"
        ),
    ],
)
def test_the_force_of_a_molecule_with_hubbard_u_repels_a_compressed_bond(spec, spin):
    """The +U term of the molecular force on the frozen grid, CuH squeezed by 0.4 Angstrom.
    The value of the +U term (the energy's dependence on the shell projections of the moving
    atom) is gated against a central difference in Rust
    (``molecular_hubbard.rs::orthonormal_projector_filled_shell_parity_and_analytic_forces``)."""
    atoms = frozen_cuh(spec, shift=-0.4, spin=spin)
    force = atoms.get_forces()[1, 2]
    if spin:
        up, down = atoms.calc.result.hubbard[0]["trace"]
        assert abs(up - down) > 0.3  # a polarized shell, not the restricted limit
    assert atoms.calc.result.force_details["scheme"] == "analytic"
    assert force > 0.5  # the hydrogen of a squeezed bond is pushed away from the copper


def test_a_molecule_naming_an_absent_element_raises_instead_of_running_without_u():
    molecule = Atoms("CuH", positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 4.46]], cell=[6.0] * 3)
    molecule.calc = Mandacaru(method="dft", xc="lda", hubbard_u=NI_D, trace=False, basis=SZ, grid_spacing=0.3)
    with pytest.raises(ValueError, match="hubbard_u names Ni, which is not in the system"):
        molecule.get_potential_energy()


def test_a_molecule_whose_dataset_lacks_the_shell_raises_instead_of_running_without_u():
    molecule = Atoms("CuH", positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 4.46]], cell=[6.0] * 3)
    molecule.calc = Mandacaru(
        method="dft", xc="lda", hubbard_u={"Cu": {"l": "f", "U": 4.0}}, trace=False, basis=SZ, grid_spacing=0.3
    )
    with pytest.raises(ValueError, match="does not have channel l = 3"):
        molecule.get_potential_energy()


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            {"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein", "f4_f2": 0.7}},
            id="liechtenstein-custom-ratios",
        ),
    ],
)
def test_a_molecule_on_a_spin_orbit_dataset_runs_spinor_hubbard_u_and_analytic_forces(spec):
    """Fully relativistic datasets run spinor Kohn-Sham with DFT+U (SCF and analytic force):
    the hydrogen of a bond squeezed by 0.4 Angstrom is pushed away from the copper."""
    atoms = frozen_cuh(spec, shift=-0.4, basis={**SZ, "paw_dataset": "lda-fr"})
    force = atoms.get_forces()[1, 2]
    assert atoms.calc.result.hubbard_energy is not None
    assert atoms.calc.result.force_details["scheme"] == "analytic"
    assert force > 0.5


GEOMETRY_REFUSALS = [
    pytest.param(
        lambda: bulk("Si", "diamond", a=5.43),
        NI_D,
        {},
        ValueError,
        "Ni, which is not in the system",
        id="element-absent",
    ),
    pytest.param(
        lambda: single("Ni", 2.0),
        {"Ni": {"l": "f", "U": 3.0}},
        {"spin": True},
        ValueError,
        "Ni dataset has no 'f' channel",
        id="no-shell",
    ),
    pytest.param(
        lambda: single("Ba"),
        {"Ba": {"l": "d", "U": 3.0}},
        {},
        ValueError,
        "'d' shell of Ba has no occupied reference wave in the lda-sr dataset set",
        id="empty-reference-d",
    ),
    pytest.param(
        lambda: single("Au"),
        {"Au": {"l": "f", "U": 3.0}},
        {},
        ValueError,
        "'f' shell of Au has no occupied reference wave in the lda-sr dataset set",
        id="empty-reference-f",
    ),
]


@pytest.mark.parametrize("make, option, extra, error, message", GEOMETRY_REFUSALS)
def test_a_geometry_the_option_cannot_use_is_refused_at_construction_with_atoms(
    make, option, extra, error, message
):
    options = dict(method="dft", hubbard_u=option, trace=False, grid_spacing=0.4, basis=SZ)
    options.update(extra)
    with pytest.raises(error, match=message):
        Mandacaru(atoms=make(), **options)


@pytest.mark.parametrize("make, option, extra, error, message", GEOMETRY_REFUSALS)
def test_the_same_refusal_comes_at_the_first_calculation_when_atoms_come_later(
    make, option, extra, error, message
):
    options = dict(method="dft", hubbard_u=option, trace=False, grid_spacing=0.4, basis=SZ)
    options.update(extra)
    atoms = make()
    atoms.calc = Mandacaru(**options)
    with pytest.raises(error, match=message):
        atoms.get_potential_energy()


# --------------------------------------------------------------------------- #
# A k mesh reduced by symmetry: the occupations are completed over the kept operations.
# --------------------------------------------------------------------------- #

SCF = {"max_iterations": 300, "tolerance": 1e-10, "density_tolerance": 5e-10, "mixing": 0.25, "history": 7,
       "width_ha": 0.05 / HARTREE_TO_EV}


def nickel_triangle(symmetry, mesh=(2, 2, 1)):
    """Three Ni atoms around a threefold axis of a hexagonal cell: 12 operations (D3h) that permute the three Hubbard
    atoms cyclically. The quadrature of the projector spheres is exactly invariant under them, so the reduced mesh
    meets the 1e-10 occupation gate (cubic operations leave a 1e-7 floor, plain DFT included)."""
    a, c, x = 5.0, 3.9, 0.28
    atoms = Atoms("Ni3", cell=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]], pbc=True,
                  scaled_positions=[[x, 0, 0], [0, x, 0], [-x, -x, 0]])
    atoms.calc = Mandacaru(method="dft", xc="lda", hubbard_u=NI_D, trace=False, basis=SZ, grid_spacing=0.42,
                           kpts={"size": mesh, "gamma": True}, symmetry=symmetry, periodic_scf_options=SCF,
                           smearing={"method": "fermi-dirac", "width": 0.05})
    return atoms


# Each quantity is its own module-scoped fixture, so that the test that first needs it is charged for it alone (the
# stress of the whole mesh is the slow one: 85 s against 45 s reduced, measured at a low machine load).
@pytest.fixture(scope="module")
def triangle_whole():
    atoms = nickel_triangle(False)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def triangle_reduced():
    atoms = nickel_triangle(True)
    atoms.get_potential_energy()
    return atoms


@pytest.fixture(scope="module")
def force_whole(triangle_whole):
    return triangle_whole.get_forces()


@pytest.fixture(scope="module")
def force_reduced(triangle_reduced):
    return triangle_reduced.get_forces()


@pytest.fixture(scope="module")
def stress_whole(triangle_whole):
    return triangle_whole.get_stress()


@pytest.fixture(scope="module")
def stress_reduced(triangle_reduced):
    return triangle_reduced.get_stress()










def test_the_response_of_a_reduced_mesh_refuses_atoms_the_operations_move():
    """The localized shift of one atom breaks the symmetry the wedge and the density completion assume."""
    atoms = nickel_triangle(True)
    atoms.get_potential_energy()
    with pytest.raises(ValueError, match="fixed by every kept operation") as error:
        atoms.calc.hubbard_response()
    assert "symmetry=False" in str(error.value)




# --------------------------------------------------------------------------- #
# A saved crystal file owns the correction.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """CuH crystal files written before the SCF (one iteration is enough to write them)."""
    folder = tmp_path_factory.mktemp("saved")
    options = dict(
        method="dft",
        xc="lda",
        grid_spacing=0.3,
        trace=False,
        basis=SZ,
        symmetry=False,
        smearing={"method": "fermi-dirac", "width": 0.01},
        periodic_scf_options={"max_iterations": 1},
    )
    for name, extra in (("plain", {}), ("four", {"hubbard_u": CU_D})):
        atoms = cuh()
        atoms.calc = Mandacaru(save_crystal=folder / f"{name}.json", **options, **extra)
        atoms.get_potential_energy()
    return folder


def test_the_option_against_a_loaded_crystal_follows_the_mismatch_rule(saved):
    short = dict(method="dft", trace=False, periodic_scf_options={"max_iterations": 1})
    # the file's own definition is accepted (one iteration is enough to pass the check)
    Mandacaru(load_crystal=saved / "four.json", hubbard_u=CU_D, **short).run()
    for option in (
        {"Cu": {"l": "d", "U": 5.0}},
        {"Cu": {"l": "d", "U": 4.0, "J": 1.0}},
        {"Cu": {"l": "f", "U": 4.0}},
        {"Cu": {"l": "d", "U": 4.0}, "Ni": {"l": "d", "U": 4.0}},
    ):
        with pytest.raises(ValueError, match="disagrees with the crystal file"):
            Mandacaru(load_crystal=saved / "four.json", hubbard_u=option, **short).run()
    with pytest.raises(ValueError, match="disagrees with the crystal file"):
        Mandacaru(load_crystal=saved / "plain.json", hubbard_u=CU_D, **short).run()


@pytest.mark.parametrize("form", ["dudarev"])
def test_spinor_crystal_dft_plus_u_scf_forces_and_stress(form):
    """The spinor crystal route takes one form; the Liechtenstein form on a spinor runs in the
    molecule test above."""
    atoms = cuh()
    atoms.calc = Mandacaru(
        method="dft",
        xc="lda",
        grid_spacing=0.5,
        trace=False,
        basis={**SZ, "paw_dataset": "lda-fr"},
        hubbard_u={"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": form}},
        smearing={"method": "fermi-dirac", "width": 0.01},
    )
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    result = atoms.calc.result
    assert result.hubbard_energy is not None
    assert len(result.hubbard) == 1
    occ = result.hubbard[0]["n"]
    assert occ.shape == (1, 10, 10)
    np.testing.assert_allclose(occ[0], occ[0].conj().T, atol=1e-12)
    forces = atoms.get_forces()
    assert forces.shape == (2, 3) and np.isfinite(forces).all()
    np.testing.assert_allclose(forces[:, :2], 0.0, atol=1e-10)
    stress = atoms.get_stress(voigt=False)
    assert stress.shape == (3, 3) and np.isfinite(stress).all()
    np.testing.assert_allclose(stress, stress.T, atol=1e-12)


def test_hubbard_response_structured_view_logging_and_molecular_cuh(tmp_path):
    import json
    from ase import Atoms

    log_path = tmp_path / "cuh_lr.log"
    mol = Atoms(
        "CuH",
        positions=[[4.0, 4.0, 3.25], [4.0, 4.0, 4.75]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    mol.calc = Mandacaru(
        method="dft",
        xc="lda",
        basis=SZ,
        grid_spacing=0.5,
        hubbard_u={"Cu": {"l": "d", "U": 0.0}},
        trace=False,
        txt=str(log_path),
    )
    mol.get_potential_energy()
    resp = mol.calc.hubbard_response(alphas=(0.05,))
    assert resp.shells == 1 and resp.channels == 1
    assert resp.u_charge[0, 0] > 0.0
    assert np.allclose(resp["u_matrix"], resp.u_matrix)
    parsed_json = json.loads(resp.to_json())
    assert parsed_json["symbols"] == ["Cu"]
    grouped = resp.hubbard_u(form="dudarev", tolerance=0.5)
    assert grouped["Cu"]["U"] > 0.0 and grouped["Cu"]["spread"] == 0.0
    log_text = log_path.read_text(encoding="utf-8")
    assert "[HUBBARD RESPONSE]" in log_text


def test_s_and_p_shells_liechtenstein_j_gt_u_and_slater_fk_round_trip():
    """s/p shells, J > U in Liechtenstein, and explicit F0/F2/F4 round-trip."""
    # p shell on O in H2O molecule (Dudarev & Liechtenstein)
    water = Atoms(
        "OH2",
        positions=[[3.0, 3.0, 3.0], [3.0, 3.76, 3.59], [3.0, 2.24, 3.59]],
        cell=[6.0] * 3,
        pbc=False,
    )
    for spec in (
        {"O": {"l": "p", "U": 3.0}},
        {"O": {"l": "p", "form": "liechtenstein", "F0": 3.0, "F2": 2.5}},
    ):
        mol = water.copy()
        mol.calc = Mandacaru(method="dft", xc="lda", basis=SZ, grid_spacing=0.5, hubbard_u=spec, trace=False)
        energy = mol.get_potential_energy()
        assert np.isfinite(energy)
        assert mol.calc.result.hubbard[0]["l"] == "p"
        assert mol.calc.result.hubbard[0]["n"].shape == (1, 3, 3)

    # s shell on H in periodic CuH crystal (SCF + forces + stress)
    crystal = cuh()
    crystal.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.5, symmetry=False,
        hubbard_u={"H": {"l": "s", "U": 2.0}}, trace=False,
        smearing={"method": "fermi-dirac", "width": 0.01},
    )
    with pytest.warns(RuntimeWarning, match=r"H 's'.*sphere fraction"):
        assert np.isfinite(crystal.get_potential_energy())
    shell_s = crystal.calc.result.hubbard[0]
    assert shell_s["l"] == "s" and shell_s["n"].shape == (1, 1, 1)
    assert shell_s["sphere_fraction"] is not None and shell_s["sphere_fraction"] < 0.70
    assert np.isfinite(crystal.get_forces()).all()
    assert np.isfinite(crystal.get_stress()).all()

    # J > U in Liechtenstein and explicit F0/F2/F4 round-trip on CuH molecule
    mol_base = Atoms("CuH", positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 4.46]], cell=[6.0] * 3)
    mol_jgt = mol_base.copy()
    mol_jgt.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.5, trace=False,
        hubbard_u={"Cu": {"l": "d", "U": 1.0, "J": 1.5, "form": "liechtenstein"}},
    )
    assert np.isfinite(mol_jgt.get_potential_energy())

    mol_fk = mol_base.copy()
    mol_fk.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.5, trace=False,
        hubbard_u={"Cu": {"l": "d", "form": "liechtenstein", "F0": 4.0, "F2": 8.0, "F4": 5.0}},
    )
    mol_uj = mol_base.copy()
    mol_uj.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.5, trace=False,
        hubbard_u={"Cu": {"l": "d", "form": "liechtenstein", "U": 4.0, "J": 13.0 / 14.0, "f4_f2": 5.0 / 8.0}},
    )
    assert mol_fk.get_potential_energy() == pytest.approx(mol_uj.get_potential_energy(), abs=1e-10)
    assert mol_fk.calc.result.hubbard_energy == pytest.approx(mol_uj.calc.result.hubbard_energy, abs=1e-10)
    assert mol_fk.calc.result.hubbard[0]["sphere_fraction"] == pytest.approx(0.96, abs=0.02)


def test_amf_form_molecule_and_crystal_end_to_end(tmp_path):
    """F5-B: Around Mean Field (form='amf') SCF, forces, excitations, stress, and snapshot.

    The AMF shell on a uniform occupation and its kernel are gated in Rust
    (``hubbard_spinor.rs::amf_spinor_uniform_shell_vanishes_collinear_parity_and_kernel_linearity_symmetry``,
    ``hubbard_liechtenstein.rs::amf_collinear_derivatives_euler_homogeneity_and_kernel_linearity_symmetry``);
    no Rust test differentiates the AMF force or stress, so the forces, the excitations and the
    stress stay here, on the coarse grid 0.5."""
    amf_spec = {"Cu": {"l": "d", "U": 4.0, "J": 0.8, "form": "amf"}}

    mol = Atoms("CuH", positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 4.46]], cell=[6.0] * 3)
    mol.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.5, hubbard_u=amf_spec, trace=False,
    )
    assert np.isfinite(mol.get_potential_energy())
    assert np.isfinite(mol.calc.result.hubbard_energy)
    f_mol = mol.get_forces()
    assert f_mol.shape == (2, 3) and np.isfinite(f_mol).all()
    exc = mol.calc.get_excitations(num_states=2)
    assert len(exc.energies) >= 2 and np.isfinite(exc.energies).all()

    resp = mol.calc.hubbard_response(alphas=(0.05,))
    grouped = resp.hubbard_u(form="amf")
    assert grouped["Cu"]["form"] == "amf"
    assert np.isfinite(grouped["Cu"]["U"])

    # Crystal: SCF + forces + stress + snapshot round-trip
    snap = tmp_path / "cuh_amf.json"
    crystal = cuh()
    crystal.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.4, symmetry=False,
        hubbard_u=amf_spec, save_crystal=snap, trace=False,
        smearing={"method": "fermi-dirac", "width": 0.01},
    )
    e_cry = crystal.get_potential_energy()
    assert np.isfinite(e_cry)
    assert np.isfinite(crystal.calc.result.hubbard_energy)
    f_cry = crystal.get_forces()
    s_cry = crystal.get_stress()
    assert np.isfinite(f_cry).all() and np.isfinite(s_cry).all()

    reloaded = cuh()
    reloaded.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.35, symmetry=False,
        load_crystal=str(snap), trace=False,
        smearing={"method": "fermi-dirac", "width": 0.01},
    )
    assert reloaded.get_potential_energy() == pytest.approx(e_cry, abs=1e-8)
    assert reloaded.calc.result.hubbard_energy == pytest.approx(
        crystal.calc.result.hubbard_energy, abs=1e-8
    )


ORTHO_SPEC = {"Cu": {"l": "d", "U": 6.0, "projector": "orthonormal"}}
ORTHO_CRYSTAL = {"smearing": {"method": "fermi-dirac", "width": 0.01}, "symmetry": False}
ORTHO_BOX = 5.5


@pytest.fixture(scope="module")
def ortho_crystal(tmp_path_factory):
    """The orthonormal-projector CuH crystal, converged once (snapshot saved) and shared by its tests."""
    snap = tmp_path_factory.mktemp("cuh_ortho") / "cuh_ortho.json"
    crystal = cuh(ORTHO_BOX)
    crystal.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.4, hubbard_u=ORTHO_SPEC,
        save_crystal=snap, trace=False, **ORTHO_CRYSTAL,
    )
    crystal.get_potential_energy()
    return crystal, snap


def test_orthonormal_projector_validation_and_molecule():
    """F5-C (U5): unknown and mixed projectors raise; the molecule's filled 3d^10 shell is at most 1."""
    with pytest.raises(ValueError, match="projector"):
        Mandacaru(method="dft", xc="lda", hubbard_u={"Cu": {"l": "d", "U": 4.0, "projector": "invalid"}})
    with pytest.raises(ValueError, match="one projector"):
        Mandacaru(
            method="dft",
            xc="lda",
            hubbard_u={
                "Cu": {"l": "d", "U": 4.0, "projector": "raw"},
                "Ni": {"l": "d", "U": 4.0, "projector": "orthonormal"},
            },
        )

    # The comparison with the raw projector (step 1) and the analytic force against a central
    # difference (step 3) of this molecule are gated in Rust, by
    # ``molecular_hubbard.rs::orthonormal_projector_filled_shell_parity_and_analytic_forces``; the
    # crystal's raw comparison by
    # ``periodic_hubbard.rs::orthonormal_projector_filled_shell_snapshot_and_spinor_parity``.
    mol_ortho = Atoms("CuH", positions=[[3.0, 3.0, 3.0], [3.0, 3.0, 4.46]], cell=[6.0] * 3)
    mol_ortho.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.35, hubbard_u=ORTHO_SPEC, trace=False,
    )
    assert np.isfinite(mol_ortho.get_potential_energy())
    ortho_occ = float(mol_ortho.calc.result.hubbard[0]["trace"][0]) / 5.0
    assert mol_ortho.calc.result.hubbard[0]["projector"] == "orthonormal"
    # A filled 3d^10 shell loses its occupancy only to the covalent 3d-H 1s mixing: 0.966 with the
    # default basis, 0.982 with energy_shift 0.1 and one semicore zeta (measured 2026-12-22); the
    # wider default orbitals mix more. Never above 1: the orthonormal shell is a projector.
    assert ortho_occ == pytest.approx(0.966, abs=0.01) and ortho_occ <= 1.0 + 1e-10


def test_orthonormal_projector_crystal_snapshot_round_trip(ortho_crystal):
    """The crystal's orthonormal shell is filled to at most 1; the snapshot reloads it; a mismatch is refused."""
    crystal, snap = ortho_crystal
    e_cry = crystal.get_potential_energy()
    assert np.isfinite(e_cry)
    assert crystal.calc.result.hubbard[0]["projector"] == "orthonormal"
    cry_occ = float(crystal.calc.result.hubbard[0]["trace"][0]) / 5.0
    # Measured 2026-12-22 (default basis, SZ, grid 0.4, 5.5 A box): 0.9907; the 7 A box gave 0.9956
    # and grid 0.35 in the 7 A box 0.963 (the old pin).
    assert cry_occ == pytest.approx(0.9907, abs=0.005) and cry_occ <= 1.0 + 1e-10

    reloaded = cuh(ORTHO_BOX)
    reloaded.calc = Mandacaru(
        method="dft", xc="lda", basis=SZ, grid_spacing=0.4, load_crystal=str(snap),
        trace=False, **ORTHO_CRYSTAL,
    )
    assert reloaded.get_potential_energy() == pytest.approx(e_cry, abs=1e-8)
    assert reloaded.calc.result.hubbard[0]["projector"] == "orthonormal"

    # Mismatched projector against loaded crystal raises ValueError
    with pytest.raises(ValueError, match="disagrees with the crystal file"):
        Mandacaru(
            method="dft", trace=False, load_crystal=str(snap),
            hubbard_u={"Cu": {"l": "d", "U": 6.0, "projector": "raw"}},
            periodic_scf_options={"max_iterations": 1},
        ).run()


def test_orthonormal_projector_crystal_forces_and_stress(ortho_crystal):
    """The orthonormal-projector crystal has finite forces and stress."""
    crystal, _ = ortho_crystal
    assert np.isfinite(crystal.get_forces()).all() and np.isfinite(crystal.get_stress()).all()


def test_float32_dft_plus_u_matches_float64():
    from mandacaru._native import BOHR_TO_ANGSTROM, HARTREE_TO_EV

    energies, forces = {}, {}
    for prec in ("float64", "float32"):
        mol = Atoms("CuH", positions=[[0, 0, 0], [0, 0, 1.46]], cell=[7.0] * 3)
        mol.calc = Mandacaru(
            method="dft", xc="lda", basis=SZ, grid_spacing=0.35, precision=prec,
            hubbard_u={"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "dudarev"}},
            trace=False, parallelization={"threads": 1},
        )
        energies[prec] = mol.get_potential_energy() / HARTREE_TO_EV
        forces[prec] = mol.get_forces() * (BOHR_TO_ANGSTROM / HARTREE_TO_EV)
    # The energy float32 arithmetic resolves at this size: 64 units of its rounding per unit of
    # |E|, the float32 scalar's bound on an energy (25 were measured: 5.8e-4 Ha at 195.7 Ha).
    resolved = 64 * np.finfo(np.float32).eps * abs(energies["float64"])
    bound = max(1e-5, resolved)
    difference = abs(energies["float32"] - energies["float64"])
    print(f"float32 energy against float64: {difference:.3e} Ha, bound {bound:.3e} Ha")
    assert difference < bound
    assert np.max(np.abs(forces["float32"] - forces["float64"])) < 1e-4
