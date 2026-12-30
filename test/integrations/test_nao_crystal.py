"""The all-electron NAO basis (``basis="NAO"``) on a crystal: the atom-centered grid of one cell
with the cell functions among the lattice images. A molecule alone in a large periodic cell has the
molecular energy, the float32 crystal follows the float64 one, and a compressed bond is restored."""

import numpy as np
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "NAO", "size": "DZP", "integration_level": 0}


def cell_of_h2(distance=0.74, xc="lda", precision="float64", pbc=True, size=6.0):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, distance]], cell=[size] * 3, pbc=pbc)
    atoms.center()
    atoms.calc = Mandacaru(method="dft", xc=xc, precision=precision, grid_spacing=0.3, basis=BASIS, kpts=(1, 1, 1))
    return atoms


def test_h2_in_a_large_cell_has_the_energy_of_the_molecule():
    molecule = cell_of_h2(pbc=False).get_potential_energy()
    crystal = cell_of_h2().get_potential_energy()
    assert abs(crystal - molecule) < 2e-2  # eV (a 6 A cell: the finite-size tail of the density)


def test_the_float32_crystal_follows_the_float64_crystal():
    wide = cell_of_h2().get_potential_energy()
    narrow = cell_of_h2(precision="float32").get_potential_energy()
    assert abs(narrow - wide) < 5e-2


def test_a_compressed_bond_in_a_cell_is_pushed_apart():
    atoms = cell_of_h2(distance=0.6, size=4.5)
    forces = atoms.get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces.sum()) < 1e-3
    assert np.abs(forces[:, :2]).max() < 1e-2


def test_the_forces_of_a_crystal_turn_with_its_cell():
    """The walls of the neighbors' confined functions cross each atom's spheres, and the angular rule of
    the default grid level resolves them: the forces of a turned chain, in the frame of its cell, stay."""
    def chain_forces(angle):
        atoms = Atoms("Be2", cell=[4.4, 4.0, 4.0], positions=[[0, 0, 0], [2.2, 0.1, 0]], pbc=True)
        atoms.rotate(angle, (1, 2, 3), rotate_cell=True)
        atoms.calc = Mandacaru(method="dft", xc="pbe", kpts=(1, 1, 1), basis={"name": "NAO", "size": "SZ"})
        return atoms.get_forces() @ (atoms.cell.array / atoms.cell.lengths()[:, None]).T

    assert np.abs(chain_forces(30.0) - chain_forces(0.0)).max() < 0.05  # eV/A (0.34 with 302 points)


def test_a_hybrid_crystal_binds_the_molecule_like_the_isolated_hybrid():
    atoms = cell_of_h2(size=5.0)
    atoms.calc = Mandacaru(method="dft", xc="pbe0", grid_spacing=0.3, kpts=(1, 1, 1), basis={**BASIS, "size": "SZ"})
    forces, crystal = atoms.get_forces(), atoms.get_potential_energy()
    atoms.set_pbc(False)
    atoms.calc = Mandacaru(method="dft", xc="pbe0", grid_spacing=0.3, basis={**BASIS, "size": "SZ"})
    assert abs(crystal - atoms.get_potential_energy()) < 0.3  # eV: the exchange hole of a 5 A cell (0.22 eV; 0.10 eV at 5.8 A)
    assert abs(forces.sum()) < 1e-3 and np.abs(forces[:, :2]).max() < 1e-2


def test_a_scalar_relativistic_crystal_gives_the_scaled_zora_correction():
    atoms = Atoms("Zn", positions=[[0, 0, 0]], cell=[6.4] * 3, pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="lda", grid_spacing=0.3, kpts=(1, 1, 1),
                           basis={**BASIS, "size": "SZ", "relativity": "scalar"})
    atoms.get_potential_energy()
    scaled = atoms.calc.result.scaled_zora()
    assert 7.0 < scaled["energy_correction_hartree"] < 10.5
    assert scaled["eigenvalues_hartree"][0][0] < 0


def test_vqe_and_adapt_vqe_run_on_the_hartree_fock_orbitals_of_a_crystal():
    """The quantum model of a small cell is correlated below its Hartree-Fock energy (one active
    orbital holds the closed-shell determinant alone), and ADAPT-VQE finds the VQE energy."""
    hartree = 27.211386245988
    energies = {}
    for name, method, orbitals in (("hf", "vqe", 1), ("vqe", "vqe", 2), ("adapt", "adapt-vqe", 2)):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]], cell=[3.5] * 3, pbc=True)
        atoms.center()
        atoms.calc = Mandacaru(method=method, grid_spacing=0.3, basis={**BASIS, "size": "SZ"}, kpts=(1, 1, 1),
                               active_space={"orbitals": orbitals}, trace=False)
        energies[name] = atoms.get_potential_energy() / hartree
    assert energies["vqe"] < energies["hf"] - 1e-3
    assert abs(energies["adapt"] - energies["vqe"]) < 1e-5


def test_hexagonal_monolayer_preserves_p6m2_symmetry_and_writes_incremental_log(tmp_path):
    """A P-6m2 hexagonal monolayer keeps all 12 space-group operations (3 IBZ k-points on 3x3x1),
    writes live setup and per-iteration rows while running, and records the full log blocks."""
    a, c = 2.75, 9.5
    cell = [[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]]
    atoms = Atoms(
        "BeH2",
        scaled_positions=[(1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.5 + 1.05 / c), (2 / 3, 1 / 3, 0.5 - 1.05 / c)],
        cell=cell,
        pbc=True,
    )
    log_path = tmp_path / "output.txt"
    atoms.calc = Mandacaru(
        method="dft",
        xc="pbe",
        basis={**BASIS, "size": "SZ"},
        kpts={"size": (3, 3, 1), "gamma": True},
        smearing={"method": "fermi-dirac", "width": 0.05},
        symmetry=True,
        txt=str(log_path),
        trace=False,
    )
    energy = atoms.get_potential_energy()
    assert np.isfinite(energy)
    raw = atoms.calc.result._raw
    assert raw["symmetry_operations"] == 12
    assert len(raw["ibz_kpoints_fractional"]) == 3
    assert raw["bloch_memory_mib"] < 128.0
    text = log_path.read_text(encoding="utf-8")
    for block in ("[SYSTEM]", "[BASIS]", "[SCF SETUP]", "[SCF ITERATIONS]", "[SCF SUMMARY]"):
        assert block in text, f"missing {block} in output.txt"
    assert "symmetry_operations: 12" in text
    assert "nk_ibz: 3" in text


def test_multigrid_vcycle_default_on_l2_crystal(tmp_path):
    # Periodic L2 default ("auto" -> vcycle, CUDA-compatible) matches explicit "off"
    h2 = Atoms("H2", positions=[[0, 0, 0], [0.76, 0, 0]], cell=[3.2] * 3, pbc=True)
    # The point group of the cell reduces the level-2 grid sweeps.
    options = {"method": "dft", "xc": "lda", "basis": {"name": "NAO", "size": "SZ", "integration_level": 2},
               "kpts": {"size": (1, 1, 1), "gamma": True}}
    p_auto = Mandacaru(**options, txt=str(tmp_path / "h2_l2_auto.txt"))
    p_off = Mandacaru(**options, periodic_scf_options={"multigrid_scf": "off"}, txt=str(tmp_path / "h2_l2_off.txt"))
    try:
        h2.calc = p_auto
        ep_auto = h2.get_potential_energy()
        h2.calc = p_off
        ep_off = h2.get_potential_energy()
        assert abs(ep_auto - ep_off) < 1e-6
    finally:
        p_auto.close()
        p_off.close()
