"""Regression tests for NAO-AE + variational quantum algorithm integrity.

Covers the bugs uncovered in the full NAO-AE + VQE/ADAPT-VQE/VASQA/VALSQA audit:
- Analytic variational forces with RI and double-factorized two-body integrals, and mean-field
  RI forces.
- Logging preface under shots > 0 (register-free problem).
- Subspace ADAPT-VQE with transfer=True (checkpoint populated, no TypeError).
- Periodic NAO-AE quantum refusal of forces/stress for subspace, embedding, and shots > 0.
- Calculator reuse across periodic -> molecular geometries without stale _supplied_model leakage.
- CalculationResult.magnetic_moments() without _geometry AttributeError.
- Quantum Born effective charges with taper=True and clean refusal of quantum IR/Raman.
- Non-empty [BASIS] log block on periodic NAO-AE quantum runs.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru


def _h2_molecule(d: float = 0.74) -> Atoms:
    mol = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, d]])
    mol.center(vacuum=3.5)
    return mol


def _h2_chain() -> Atoms:
    return Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.85]],
        cell=[6.0, 6.0, 3.0],
        pbc=[True, True, True],
    )


def _nao_sz():
    return {"name": "NAO-AE", "size": "SZ", "integration_level": 1}


SMALL = {"name": "NAO-AE", "size": "SZ", "integration_level": 0, "points": 600}


@pytest.mark.parametrize("two_body, precision", [
    ("ri-v", "float64"), ("ri-lvl", "float64"), ("ri-v", "float32"),
    ({"method": "ri-v", "representation": "double-factorized", "truncation": 0.1}, "float64"),
    ({"method": "ri-lvl", "representation": "double-factorized", "truncation": 0.1}, "float64")],
    ids=["ri-v", "ri-lvl", "ri-v-float32", "ri-v-double-factorized", "ri-lvl-double-factorized"])
def test_molecular_nao_ae_ri_variational_force_is_physical(two_body, precision):
    """The fit's derivative: a compressed bond is pushed apart and the net force vanishes."""
    _, forces = _adapt_forces(_h2_molecule(0.55), SMALL, two_body, precision=precision)
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < (1e-5 if precision == "float64" else 1e-2)


def test_molecular_nao_ae_ri_keeps_the_mean_field_force():
    mol_mf = _h2_molecule()
    mol_mf.calc = Mandacaru(method="rhf", basis=SMALL, grid_spacing=0.6, two_body="ri-v",
                            trace=False)
    f = mol_mf.get_forces()
    assert f.shape == (2, 3)
    assert np.all(np.isfinite(f))


@pytest.mark.parametrize("two_body, precision", [
    ("ri-v", "float64"), ("ri-lvl", "float64"), ("ri-lvl", "float32")],
    ids=["ri-v", "ri-lvl", "ri-lvl-float32"])
def test_molecular_nao_ae_ri_generalized_hartree_fock_force_is_the_restricted_one(two_body,
                                                                                  precision):
    """A closed shell solved as spinors has the energy and force of its restricted solution on the
    same fitted integrals, and a compressed bond is pushed apart."""
    results = []
    for method in ("rhf", "ghf"):
        atoms = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.2]])
        atoms.center(vacuum=3.5)
        atoms.calc = Mandacaru(method=method, basis=SMALL, grid_spacing=0.6, two_body=two_body,
                               precision=precision, trace=False)
        results.append((atoms.get_potential_energy(), atoms.get_forces()))
    (energy, forces), (spinor_energy, spinor_forces) = results
    assert spinor_forces[1, 2] > 0.5 and spinor_forces[0, 2] < -0.5
    assert abs(spinor_energy - energy) < (1e-6 if precision == "float64" else 1e-2)
    np.testing.assert_allclose(spinor_forces, forces,
                               atol=1e-5 if precision == "float64" else 5e-2)


def _adapt_forces(atoms, basis, two_body=None, **options):
    atoms.calc = Mandacaru(method="adapt-vqe", basis=basis, grid_spacing=0.6, two_body=two_body,
                           convergence={"gradient": 1e-6, "energy": 1e-9}, trace=False, **options)
    return atoms.get_potential_energy(), atoms.get_forces()


def _factorized(truncation_ev):
    return {"representation": "double-factorized", "truncation": truncation_ev}


def test_molecular_nao_ae_double_factorized_variational_force_follows_the_dense_one():
    """Truncation 0 is the dense force; truncated (pairs dropped), the force of a compressed bond
    still pushes the atoms apart and the net force vanishes."""
    basis = {"name": "NAO-AE", "size": "DZ", "integration_level": 0, "points": 600}
    active = {"orbitals": 3}
    energy, dense = _adapt_forces(_h2_molecule(0.55), basis, active_space=active)
    e0, zero = _adapt_forces(_h2_molecule(0.55), basis, _factorized(0.0), active_space=active)
    assert abs(e0 - energy) < 1e-6
    np.testing.assert_allclose(zero, dense, atol=1e-6)
    _, cut = _adapt_forces(_h2_molecule(0.55), basis, _factorized(0.3), active_space=active)
    assert cut[1, 2] > 0.5 and cut[0, 2] < -0.5
    assert np.abs(cut.sum(axis=0)).max() < 1e-6
    assert np.abs(cut - dense).max() > 1e-6


@pytest.mark.parametrize("two_body, precision", [
    (None, "float64"), (_factorized(0.1), "float64"), (_factorized(0.1), "float32"),
    ({"method": "ri-v", "representation": "double-factorized", "truncation": 0.1}, "float64")],
    ids=["dense", "double-factorized", "double-factorized-float32", "ri-v-double-factorized"])
def test_molecular_nao_ae_spin_orbit_variational_force_is_physical(two_body, precision):
    """A spinor reference of a scalar-relativistic basis with its spin-orbit term, dense and
    double-factorized above truncation 0: a compressed bond is pushed apart, no net force. In
    float32 the run also checkpoints a Hamiltonian Hermitian to float32 roundoff."""
    basis = {"name": "NAO-AE", "size": "SZ", "integration_level": 0, "points": 600,
             "relativity": "scalar", "spin_orbit": True}
    atoms = Atoms("HF", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.70]])
    atoms.center(vacuum=3.5)
    _, forces = _adapt_forces(atoms, basis, two_body, precision=precision,
                              active_space={"frozen": 4, "orbitals": 2}, max_iterations=20)
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert np.abs(forces.sum(axis=0)).max() < (1e-5 if precision == "float64" else 1e-2)


def test_shots_with_txt_log_does_not_crash_in_quantum_preface(tmp_path):
    mol = _h2_molecule()
    log_path = tmp_path / "shots_vqe.log"
    mol.calc = Mandacaru(
        method="vqe",
        basis=_nao_sz(),
        grid_spacing=0.6,
        shots=256,
        optimizer={"method": "COBYLA", "maxiter": 6},
        txt=str(log_path),
        trace=False,
    )
    e = mol.get_potential_energy()
    assert np.isfinite(e)
    text = log_path.read_text()
    assert "[BASIS]" in text
    assert "[PERFORMANCE]" in text


def test_subspace_adapt_vqe_checkpoint_and_transfer_refusal():
    with pytest.raises(NotImplementedError, match="subspace-adapt-vqe"):
        Mandacaru(
            method="subspace-adapt-vqe",
            basis=_nao_sz(),
            num_states=2,
            transfer=True,
            max_iterations=2,
            trace=False,
        )
    calc = Mandacaru(
        method="subspace-adapt-vqe",
        basis=_nao_sz(),
        grid_spacing=0.6,
        num_states=2,
        max_iterations=2,
        trace=False,
    )
    r1 = calc.run(_h2_molecule(0.74))
    assert calc.checkpoint is not None
    assert np.isfinite(r1.optimal_energy)


def test_periodic_nao_ae_quantum_refuses_subspace_and_shots_forces_and_stress():
    cell = _h2_chain()
    calc_sub = Mandacaru(
        method="subspace-vasqa",
        basis=_nao_sz(),
        num_states=2,
        max_steps=2,
        seed=3,
        trace=False,
    )
    cell.calc = calc_sub
    with pytest.raises(NotImplementedError, match="subspace"):
        cell.get_forces()
    with pytest.raises(NotImplementedError, match="subspace"):
        cell.get_stress()

    calc_shots = Mandacaru(
        method="vqe",
        basis=_nao_sz(),
        shots=64,
        optimizer={"method": "COBYLA", "maxiter": 4},
        trace=False,
    )
    cell.calc = calc_shots
    with pytest.raises(NotImplementedError, match="state vector|circuit"):
        cell.get_forces()
    with pytest.raises(NotImplementedError, match="state vector|circuit"):
        cell.get_stress()


def test_periodic_nao_ae_quantum_does_not_poison_reused_calculator_and_logs_basis(tmp_path):
    log_path = tmp_path / "periodic_vqe.log"
    calc = Mandacaru(
        method="vqe",
        basis=_nao_sz(),
        txt=str(log_path),
        trace=False,
    )
    r_crystal = calc.run(_h2_chain())
    assert np.isfinite(r_crystal.optimal_energy)
    # magnetic_moments() must not raise AttributeError on a supplied/periodic quantum result.
    mm = r_crystal.magnetic_moments()
    assert isinstance(mm, np.ndarray)

    log_text = log_path.read_text()
    assert "name" in log_text and "NAO-AE" in log_text
    assert "all-electron" in log_text

    # Reusing the same calculator on an isolated molecule must NOT solve the stale crystal model.
    r_mol = calc.run(_h2_molecule(0.74))
    r_fresh = Mandacaru(method="vqe", basis=_nao_sz(), trace=False).run(_h2_molecule(0.74))
    assert r_mol.optimal_energy == pytest.approx(r_fresh.optimal_energy, abs=1e-6)


def test_tapered_vqe_born_charges_and_quantum_ir_raman_refusal():
    mol = Atoms("LiH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.6]])
    mol.center(vacuum=3.5)
    calc = Mandacaru(
        method="vqe",
        basis=_nao_sz(),
        grid_spacing=0.6,
        active_space={"frozen": "auto", "orbitals": 2},
        taper=True,
        trace=False,
    )
    mol.calc = calc
    mol.get_potential_energy()
    z_star = calc.get_born_effective_charges(displacement=0.01)
    assert np.asarray(z_star["charges"]).shape == (2, 3, 3)
    assert np.all(np.isfinite(z_star["charges"]))

    with pytest.raises(NotImplementedError, match="IR/Raman|quantum"):
        calc.get_ir_raman_spectrum()
