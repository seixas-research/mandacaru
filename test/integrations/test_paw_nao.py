"""PAW-NAO molecules: PAW physics on the atom-centered grids of the NAO basis."""

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru

BASIS = {"name": "PAW-NAO", "size": "DZP", "energy_shift": None, "integration_level": 0}


def molecule(symbols, positions, *, xc="lda", charge=0, cell=(12.0, 12.0, 12.0), calc_opts=None, **options):
    atoms = Atoms(symbols, positions=positions, cell=cell)
    atoms.calc = Mandacaru(
        method="dft", xc=xc, charge=charge, basis={**BASIS, **options}, trace=False, **(calc_opts or {})
    )
    return atoms


def test_a_stretched_bond_is_restored_and_a_free_molecule_feels_no_net_force():
    atoms = molecule("H2", [[0, 0, 0], [0, 0, 1.4]])
    forces = atoms.get_forces()
    assert forces[0, 2] > 0.05 and forces[1, 2] < -0.05
    assert np.abs(forces[:, :2]).max() < 1e-6
    trimer = molecule("H3", [[0, 0, 0], [0.06, 0.8, 0.09], [-0.04, -0.2, 1.05]], charge=1)
    assert np.abs(trimer.get_forces().sum(axis=0)).max() < 1e-6


def test_no_cell_molecule_matches_boxed_energy_and_ignores_grid_spacing():
    """Like NAO, PAW-NAO integrates on atom-centered grids and needs no simulation box."""
    free = molecule("H2", [[0, 0, 0], [0, 0, 0.9]], xc="pbe", cell=None)
    boxed = molecule("H2", [[0, 0, 0], [0, 0, 0.9]], xc="pbe", cell=[12.0, 12.0, 12.0], calc_opts={"grid_spacing": 0.45})
    assert abs(free.get_potential_energy() - boxed.get_potential_energy()) < 1e-8
    assert np.allclose(free.get_forces(), boxed.get_forces(), atol=1e-8)


def test_the_energy_does_not_depend_on_where_the_molecule_sits():
    """The grid moves with the atoms: a rigid translation changes nothing."""
    positions = np.array([[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])
    energies = []
    for shift in ([0.0, 0.0, 0.0], [0.371, -0.529, 0.813]):
        atoms = molecule("OH2", positions + shift)
        energies.append(atoms.get_potential_energy())
    assert abs(energies[0] - energies[1]) < 1e-8


def test_pbe_r2scan_pbe0_and_hse06_restore_a_stretched_bond_with_zero_net_force():
    for xc in ("pbe", "r2scan", "pbe0", "hse06"):
        atoms = molecule("H2", [[0, 0, 0], [0, 0, 1.3]], xc=xc, size="SZ", cell=None)
        forces = atoms.get_forces()
        assert forces[0, 2] > 0.05 and forces[1, 2] < -0.05, (xc, forces)
        assert np.abs(forces.sum(axis=0)).max() < 1e-6, (xc, forces)


def test_hubbard_u_raises_energy_and_preserves_zero_net_force():
    def o2(u_spec):
        atoms = Atoms("O2", positions=[[0, 0, -0.605], [0, 0, 0.605]])
        atoms.set_initial_magnetic_moments([1.0, 1.0])
        atoms.calc = Mandacaru(
            method="dft", xc="pbe",
            basis={**BASIS, "size": "SZ"},
            hubbard_u=u_spec, trace=False,
        )
        return atoms

    plain, with_u = o2(None), o2({"O": {"l": "p", "U": 4.0}})
    e_plain, e_u = plain.get_potential_energy(), with_u.get_potential_energy()
    assert e_u > e_plain + 0.01
    assert np.abs(with_u.get_forces().sum(axis=0)).max() < 1e-6


def test_spin_orbit_and_noncollinear_magnetism_work_for_paw_nao():
    # 1. Tilted noncollinear O2 matches collinear O2 triplet energy and keeps zero net force.
    o2_col = Atoms("O2", positions=[[0, 0, -0.605], [0, 0, 0.605]])
    o2_col.set_initial_magnetic_moments([1.0, 1.0])
    o2_col.calc = Mandacaru(method="dft", xc="pbe", basis={**BASIS, "size": "SZ"}, trace=False)
    o2_nc = Atoms("O2", positions=[[0, 0, -0.605], [0, 0, 0.605]])
    o2_nc.set_initial_magnetic_moments([[0.6, 0.0, 0.8], [0.6, 0.0, 0.8]])
    o2_nc.calc = Mandacaru(method="dft", xc="pbe", basis={**BASIS, "size": "SZ"}, trace=False)
    assert abs(o2_col.get_potential_energy() - o2_nc.get_potential_energy()) < 1e-4
    assert np.abs(o2_nc.get_forces().sum(axis=0)).max() < 1e-6

    # 2. Dirac spin-orbit HBr (pbe-fr) restores a stretched bond with zero net force.
    hbr = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.7]])
    hbr.calc = Mandacaru(
        method="dft", xc="pbe",
        basis={**BASIS, "size": "SZ", "paw_dataset": "pbe-fr"},
        trace=False,
    )
    forces = hbr.get_forces()
    assert hbr.calc.integrals.has_spin_orbit
    assert forces[0, 2] > 0.05 and forces[1, 2] < -0.05
    assert np.abs(forces.sum(axis=0)).max() < 1e-6


def test_precision_float32_is_refused_by_name():
    atoms = molecule("H2", [[0, 0, 0], [0, 0, 0.74]])
    atoms.calc = Mandacaru(method="dft", xc="lda", basis=BASIS, precision="float32", trace=False)
    with pytest.raises(ValueError, match="PAW-NAO"):
        atoms.get_potential_energy()


def test_an_unknown_integration_level_is_refused():
    with pytest.raises(ValueError, match="integration_level"):
        Mandacaru(method="dft", xc="lda", basis={**BASIS, "integration_level": 3})


def test_hf_quantum_methods_and_active_space_forces():
    sz = {**BASIS, "size": "SZ"}
    h2_rhf = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.15]])
    h2_rhf.calc = Mandacaru(method="rhf", basis=sz, trace=False)
    e_rhf = h2_rhf.get_potential_energy()
    f_rhf = h2_rhf.get_forces()
    assert f_rhf[0, 2] > 0.05 and f_rhf[1, 2] < -0.05
    assert np.abs(f_rhf.sum(axis=0)).max() < 1e-6

    for method in ("vqe", "adapt-vqe", "vasqa", "valsqa"):
        extra = {"max_steps": 12, "seed": 7} if method in ("vasqa", "valsqa") else {}
        h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.15]])
        h2.calc = Mandacaru(method=method, basis=sz, trace=False, **extra)
        e_q = h2.get_potential_energy()
        assert e_q <= e_rhf + 1e-6
        if method in ("vqe", "adapt-vqe"):
            assert e_q < e_rhf - 0.05
            f_q = h2.get_forces()
            assert f_q[0, 2] > 0.05 and f_q[1, 2] < -0.05
            assert np.abs(f_q.sum(axis=0)).max() < 1e-6

    lih = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 2.5]])
    lih.calc = Mandacaru(
        method="adapt-vqe",
        basis={**BASIS, "size": "DZ"},
        active_space={"method": "energy", "orbitals": 2, "frozen": 1},
        trace=False,
    )
    f_lih = lih.get_forces()
    assert f_lih[0, 2] > 0.05 and f_lih[1, 2] < -0.05
    assert np.abs(f_lih.sum(axis=0)).max() < 1e-6

    hbr = Atoms("HBr", positions=[[0, 0, 0], [0, 0, 1.7]])
    hbr.calc = Mandacaru(method="ghf", basis={**sz, "paw_dataset": "pbe-fr"}, trace=False)
    f_hbr = hbr.get_forces()
    assert f_hbr[0, 2] > 0.05 and f_hbr[1, 2] < -0.05
    assert np.abs(f_hbr.sum(axis=0)).max() < 1e-6


def test_tddft_real_time_embedding_and_feature_refusals():
    sz = {**BASIS, "size": "SZ"}
    h2o = Atoms("OH2", positions=[[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]])
    h2o.calc = Mandacaru(method="dft", xc="pbe", basis=sz, trace=False)
    h2o.get_potential_energy()
    dip = h2o.get_dipole_moment()
    assert abs(dip[2]) > 0.1
    exc = h2o.calc.get_excitations(num_states=2, approximation="casida")
    assert len(exc.energies) == 2 and exc.energies[0] > 0.0
    rt = h2o.calc.get_real_time(duration=0.012, time_step=0.002, strength=1e-4, kernel="hartree")
    assert len(rt.times) == 7 and rt.energy_drift < 1e-2

    # PBET embedding energy works; embedded analytic forces raise NotImplementedError.
    cluster = Atoms("H2He", positions=[[0, 0, 0], [0, 0, 0.8], [0, 0, 3.5]])
    cluster.calc = Mandacaru(
        method="adapt-vqe",
        basis=sz,
        embedding={"xc": "pbe", "active_atoms": [0, 1], "active_orbitals": 2},
        trace=False,
    )
    assert np.isfinite(cluster.get_potential_energy())
    with pytest.raises(NotImplementedError):
        cluster.get_forces()

    # Molecular implicit solvation and excited-state forces raise NotImplementedError naming PAW-NAO.
    h2_solv = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    h2_solv.calc = Mandacaru(method="dft", xc="pbe", basis=sz, solvent="water", trace=False)
    with pytest.raises(NotImplementedError, match="PAW-NAO"):
        h2_solv.get_potential_energy()

    h2_exc = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    h2_exc.calc = Mandacaru(method="dft", xc="pbe", basis=sz, excited_state={"root": 1}, trace=False)
    with pytest.raises(NotImplementedError, match="PAW-NAO"):
        h2_exc.get_forces()
