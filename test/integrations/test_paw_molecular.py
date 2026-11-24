"""The molecular PAW-LCAO adapter (``integrations/paw_molecular.py``)."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru



def _oxygen(cell):
    return Atoms("O2", positions=[[0, 0, 0], [0, 0, 1.21]], cell=cell)


def test_a_molecule_without_a_cell_raises_as_on_every_molecular_route():
    """A zero cell used to become a 2 x 2 x 2 box on the PAW route, and the SCF
    converged there to an energy thousands of eV off (O2: -3902 eV against
    -860 eV in a real box). The all-electron route raised; both raise now."""
    for basis in ("HAO", {"name": "PAW-LCAO", "size": "SZ"}):
        atoms = _oxygen(None)
        atoms.calc = Mandacaru(method="rhf", basis=basis, grid_spacing=0.3)
        with pytest.raises(ValueError, match="nondegenerate cell or an explicit grid"):
            atoms.get_potential_energy()


def test_the_box_is_the_shared_molecular_box():
    """The PAW route samples the box every molecular route uses: centered on the
    mean atomic position, spanning the cell at the requested spacing."""
    atoms = _oxygen(np.diag([5.0, 5.0, 6.2]))
    atoms.center()
    atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.3)
    atoms.get_potential_energy()
    assert tuple(atoms.calc.integrals.grid.shape) == (18, 18, 22)


def test_a_multi_atom_molecule_gives_the_same_bits_on_every_thread_count():
    """The one-center local and electrostatic matrices sum one partial per atom in atom order on
    every thread count: the SCF energy and the one-body matrix of H2O did differ by 4.4e-11 eV and
    1.3e-13 Ha between one and four threads when the serial route used a single accumulator."""
    runs = []
    for threads in (1, 2, 4):
        atoms = Atoms("OH2", positions=[[0, 0, 0], [0.76, 0, 0.59], [-0.76, 0, 0.59]])
        atoms.center(vacuum=3.0)
        atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"},
                               grid_spacing=0.4, parallelization={"threads": threads})
        runs.append((atoms.get_potential_energy(), atoms.calc.integrals.snapshot()))
    for energy, snapshot in runs[1:]:
        assert energy == runs[0][0]
        for name in ("overlap", "kinetic", "potential", "one_body"):
            assert np.array_equal(snapshot[name], runs[0][1][name]), name


def silane():
    """SiH4: silicon's frozen core is 1s 2s 2p, three closed subshells."""
    d = 1.48 / 3 ** 0.5
    atoms = Atoms("SiH4", positions=[[0, 0, 0], [d, d, d], [d, -d, -d], [-d, d, -d], [-d, -d, d]],
                  cell=[7, 7, 7])
    atoms.center()
    return atoms


@pytest.mark.parametrize("active_space", [None, {"orbitals": 6}])
def test_a_hamiltonian_over_a_multi_shell_core_carries_its_core_valence_exchange(active_space):
    """The second-quantized Hamiltonian over silicon's frozen 1s 2s 2p core (the dense model and
    an active space) carries the valence's exchange with that core, built from the dataset's
    stored core states (owner Q9); it was refused for any core beyond a closed 1s shell."""
    atoms = silane()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.3, active_space=active_space)
    assert np.isfinite(atoms.get_potential_energy())
    assert atoms.calc.result.hamiltonian is not None


def test_hartree_fock_runs_over_a_multi_shell_core():
    atoms = silane()
    atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3)
    assert np.isfinite(atoms.get_potential_energy())


def test_hybrid_runs_over_a_multi_shell_core():
    """HSE06 includes screened core-valence exact exchange and consistent semilocal core subtraction
    for multi-shell frozen cores (e.g. Si 1s 2s 2p), so hybrid DFT runs on SiH4 just as PBE and RHF do."""
    atoms = silane()
    atoms.calc = Mandacaru(method="dft", xc="hse06", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.3)
    assert np.isfinite(atoms.get_potential_energy())


@pytest.mark.parametrize("collinear", ["rhf", "uhf"])
def test_collinear_hf_refuses_spin_orbit_dataset(collinear):
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    atoms.calc = Mandacaru(
        method=collinear,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"},
        grid_spacing=0.35,
    )
    with pytest.raises(NotImplementedError, match="spin-orbit"):
        atoms.get_potential_energy()


def test_spin_orbit_ghf_and_vqe_run_with_spinor_reference():
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms.calc = Mandacaru(method="ghf", basis=basis_fr, grid_spacing=0.35)
    e_ghf = atoms.get_potential_energy()
    assert np.isfinite(e_ghf)
    assert atoms.calc.result.hamiltonian is not None
    for q_method in ("vqe", "adapt-vqe"):
        atoms.calc = Mandacaru(method=q_method, basis=basis_fr, grid_spacing=0.35)
        e_q = atoms.get_potential_energy()
        assert np.isfinite(e_q)
        assert e_q < e_ghf - 0.1



def test_spin_orbit_ghf_force_is_the_analytic_spinor_gradient():
    """``method="ghf"`` on a spin-orbit dataset has analytic forces (the spinor Hartree-Fock gradient
    in Rust, gated against a fixed-density finite difference in ``molecular_spinor_hartree_fock_force``)."""
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0.05, 0.03, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms.calc = Mandacaru(method="ghf", basis=basis_fr, grid_spacing=0.35, trace=False)
    forces = atoms.get_forces()
    assert forces.shape == (2, 3) and np.all(np.isfinite(forces))
    assert atoms.calc.result.force_details["scheme"] == "analytic"
    assert abs(forces[:, 2]).max() > 1e-3


def _spin_orbit_hbr(stretch=0.0):
    """The tilted HBr molecule with its bond stretched by ``stretch`` Angstrom: each atom moves by
    half of it along the bond, so the centroid (and with it the grid) stays where it is."""
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0.05, 0.03, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    bond = _bond(atoms)
    atoms.positions[0] -= stretch / 2 * bond
    atoms.positions[1] += stretch / 2 * bond
    return atoms


def _bond(atoms):
    bond = atoms.positions[1] - atoms.positions[0]
    return bond / np.linalg.norm(bond)


#: Three bond-stretch steps (Angstrom) of the central difference of the reconverged energy,
#: Richardson-extrapolated (the extrapolation's own truncation estimate is added to the tolerance).
#: The variational force of a PAW-LCAO molecule is the internal-direction projection of the energy
#: gradient: translations and rotations are removed, so on a tilted molecule it is the derivative of
#: the energy along the bond, not along a Cartesian axis (the Cartesian derivative keeps the torque
#: of the anisotropic grid, 4.2e-4 eV/A at 0.35 Angstrom). The oracle is that derivative; the measured
#: miss is 1.5e-9 eV/A (``vqe`` and ``adapt-vqe``), and the tolerance is 1e-6.
FORCE_STEPS = (0.004, 0.002, 0.001)
FORCE_TOLERANCE = 1e-6


@pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
def test_spin_orbit_variational_force_is_the_derivative_of_the_energy(method):
    """A VQE or ADAPT-VQE state on the spinor reference of a spin-orbit dataset has the analytic
    variational force (the spinor orbital response, the spin-orbit projection term and the
    deterministic Kramers-pair frame, gated in Rust in ``molecular_spinor_variational_force``): the
    force returned is the internal-direction projection, so along the bond it is the Richardson-
    extrapolated central difference of the reconverged energy under a symmetric bond stretch."""
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    options = dict(
        method=method, basis=basis_fr, grid_spacing=0.35, trace=False,
        scf_options={"tolerance": 1e-12}, convergence={"gradient": 1e-7, "energy": 1e-9}, max_iterations=80,
    )
    atoms = _spin_orbit_hbr()
    atoms.calc = Mandacaru(**options)
    forces = atoms.get_forces()
    assert atoms.calc.result.force_details["scheme"] == "analytic"
    assert forces.shape == (2, 3) and np.all(np.isfinite(forces))
    assert abs(forces[:, 2]).max() > 1e-2
    central = []
    for step in FORCE_STEPS:
        energies = []
        for sign in (1, -1):
            shifted = _spin_orbit_hbr(sign * step)
            shifted.calc = Mandacaru(**options)
            energies.append(shifted.get_potential_energy())
        central.append(-(energies[0] - energies[1]) / (2 * step))
    first = [(4 * b - a) / 3 for a, b in zip(central, central[1:])]
    finite_difference = (16 * first[1] - first[0]) / 15
    estimate = abs(first[1] - first[0]) / 15
    along_bond = _bond(atoms) @ (forces[1] - forces[0]) / 2
    print(f"{method}: analytic {along_bond:+.8f}, central {central}, Richardson {finite_difference:+.8f}, "
          f"miss {abs(along_bond - finite_difference):.2e} eV/A, truncation estimate {estimate:.2e}")
    assert along_bond == pytest.approx(finite_difference, abs=FORCE_TOLERANCE + estimate)


def test_spin_orbit_variational_force_refuses_what_it_does_not_cover():
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms = _spin_orbit_hbr()
    atoms.calc = Mandacaru(method="subspace-vqe", basis=basis_fr, grid_spacing=0.35, trace=False)
    with pytest.raises(NotImplementedError, match="spinor"):
        atoms.get_forces()
