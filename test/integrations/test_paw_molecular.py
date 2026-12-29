"""The molecular PAW-LCAO adapter (``integrations/paw_molecular.py``)."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru



def _oxygen(cell):
    return Atoms("O2", positions=[[0, 0, 0], [0, 0, 1.21]], cell=cell)


def test_a_molecule_without_a_cell_raises_on_paw_and_needs_none_all_electron():
    """A zero cell used to become a 2 x 2 x 2 box on the PAW route, and the SCF
    converged there to an energy thousands of eV off (O2: -3902 eV against
    -860 eV in a real box), so the PAW route raises. The all-electron basis integrates on
    atom-centered points and needs no box: its energy is the boxed one."""
    atoms = _oxygen(None)
    atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.3)
    with pytest.raises(ValueError, match="nondegenerate cell or an explicit grid"):
        atoms.get_potential_energy()
    energies = []
    for cell in (None, [6.0, 6.0, 7.0]):
        atoms = _oxygen(cell)
        atoms.calc = Mandacaru(method="rhf", basis={"name": "NAO-AE", "size": "SZ"}, trace=False)
        energies.append(atoms.get_potential_energy())
    assert energies[0] == pytest.approx(energies[1], abs=1e-8)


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
    stored core states; it was refused for any core beyond a closed 1s shell."""
    atoms = silane()
    atoms.calc = Mandacaru(method="dft", xc="lda", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.45, active_space=active_space)
    assert np.isfinite(atoms.get_potential_energy())
    assert atoms.calc.result.hamiltonian is not None


def test_hartree_fock_runs_over_a_multi_shell_core():
    atoms = silane()
    atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.45)
    assert np.isfinite(atoms.get_potential_energy())


def test_hybrid_runs_over_a_multi_shell_core():
    """HSE06 includes screened core-valence exact exchange and consistent semilocal core subtraction
    for multi-shell frozen cores (e.g. Si 1s 2s 2p), so hybrid DFT runs on SiH4 just as PBE and RHF do."""
    atoms = silane()
    atoms.calc = Mandacaru(method="dft", xc="hse06", basis={"name": "PAW-LCAO", "size": "SZ"},
                           grid_spacing=0.6)
    assert np.isfinite(atoms.get_potential_energy())


@pytest.mark.parametrize("collinear", ["rhf", "uhf"])
def test_collinear_hf_refuses_spin_orbit_dataset(collinear):
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    atoms.calc = Mandacaru(
        method=collinear,
        basis={"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"},
        grid_spacing=0.45,
    )
    with pytest.raises(NotImplementedError, match="spin-orbit"):
        atoms.get_potential_energy()


def test_spin_orbit_ghf_and_vqe_run_with_spinor_reference():
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms.calc = Mandacaru(method="ghf", basis=basis_fr, grid_spacing=0.45)
    e_ghf = atoms.get_potential_energy()
    assert np.isfinite(e_ghf)
    model = atoms.calc.result.hamiltonian
    assert model is not None
    for q_method in ("vqe", "adapt-vqe"):
        # The same spinor model: the quantum run needs no second SCF.
        e_q = Mandacaru(method=q_method, native_model=model, trace=False).run().optimal_energy
        assert np.isfinite(e_q)
        assert e_q < e_ghf - 0.1



def test_spin_orbit_ghf_force_is_the_analytic_spinor_gradient():
    """``method="ghf"`` on a spin-orbit dataset has analytic forces (the spinor Hartree-Fock gradient
    in Rust, gated against a fixed-density finite difference in ``molecular_spinor_hartree_fock_force``)."""
    atoms = Atoms("HBr", positions=[[0, 0, 0], [0.05, 0.03, 1.41]], cell=[6.0, 6.0, 7.0])
    atoms.center()
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms.calc = Mandacaru(method="ghf", basis=basis_fr, grid_spacing=0.45, trace=False)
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


@pytest.mark.parametrize("method", ["vqe", "adapt-vqe"])
def test_spin_orbit_variational_force_repels_a_compressed_bond(method):
    """A VQE or ADAPT-VQE state on the spinor reference of a spin-orbit dataset has the analytic
    variational force (the spinor orbital response, the spin-orbit projection term and the
    deterministic Kramers-pair frame, gated in Rust against the reconverged energy in
    ``molecular_spinor_variational_force``). The force returned is the internal-direction
    projection (translations and rotations removed), so on HBr squeezed from 1.41 to 1.06
    Angstrom it pushes the two atoms apart along the bond, equal and opposite."""
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms = _spin_orbit_hbr(-0.35)
    atoms.calc = Mandacaru(method=method, basis=basis_fr, grid_spacing=0.45, trace=False,
                           convergence={"gradient": 1e-7, "energy": 1e-9}, max_iterations=80)
    forces = atoms.get_forces()
    assert atoms.calc.result.force_details["scheme"] == "analytic"
    assert forces.shape == (2, 3) and np.all(np.isfinite(forces))
    along_bond = _bond(atoms) @ (forces[1] - forces[0]) / 2
    assert along_bond > 0.5, along_bond
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_spin_orbit_variational_force_refuses_what_it_does_not_cover():
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    atoms = _spin_orbit_hbr()
    atoms.calc = Mandacaru(method="subspace-vqe", basis=basis_fr, grid_spacing=0.45, trace=False)
    with pytest.raises(NotImplementedError, match="spinor"):
        atoms.get_forces()


def test_spin_orbit_dft_molecule_energy_and_force_in_both_precisions():
    """``method="dft"`` on a spin-orbit dataset (HBr on ``pbe-fr``) is a spinor Kohn-Sham run with
    analytic forces: a compressed bond is repelled along the bond, equal and opposite, and float32
    follows float64 (the energy to 1e-4 relative, the bond force to 5e-2 eV/Angstrom)."""
    basis_fr = {"name": "PAW-LCAO", "size": "SZ", "paw_dataset": "pbe-fr"}
    results = {}
    for precision in ("float64", "float32"):
        atoms = _spin_orbit_hbr(-0.35)
        atoms.calc = Mandacaru(method="dft", xc="pbe", basis=basis_fr, grid_spacing=0.45,
                               trace=False, precision=precision)
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert atoms.calc.result.force_details["scheme"] == "analytic"
        assert np.isfinite(energy) and np.all(np.isfinite(forces))
        along_bond = _bond(atoms) @ (forces[1] - forces[0]) / 2
        assert along_bond > 0.5, along_bond
        assert np.abs(forces.sum(axis=0)).max() < 1e-3
        results[precision] = (energy, along_bond)
    (e64, f64), (e32, f32) = results["float64"], results["float32"]
    assert abs(e32 - e64) < 1e-4 * abs(e64)
    assert abs(f32 - f64) < 5e-2
