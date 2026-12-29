# -*- coding: utf-8 -*-
# file: test/algorithms/test_two_body_representation.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""``two_body={"representation": "double-factorized", "truncation": tau}`` through
``Mandacaru``: the active-space Hamiltonian is built from the rotated Cholesky vectors
and their eigen decompositions, never from the ``n^4`` tensor.

The independent reference is the dense route (the tensor and its fermion monomials):
untruncated, both give the same qubit Hamiltonian and the same ADAPT-VQE energy; the
readers of the dense tensor refuse the factorized model by name, and the run log states
the truncation in its energy unit. The operator equality and the energy bound at stated
truncations are pinned in Rust (``crates/mandacaru-core/tests/molecular_double_factorized.rs``).
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils.logging import parse_output

H4 = dict(symbols="H4", positions=[[3, 3, 2.2 + 0.9 * i] for i in range(4)],
          cell=[6.0, 6.0, 7.5], pbc=False)
OPTIONS = dict(method="adapt-vqe", basis={"name": "NAO-AE", "size": "DZ"},
               active_space={"orbitals": 4}, pool="fermionic",
               max_iterations=4, trace=False)


def run(tmp_path, name, **two_body):
    atoms = Atoms(**H4)
    out = str(tmp_path / f"{name}.txt")
    atoms.calc = Mandacaru(**OPTIONS, txt=out,
                           two_body={"method": "cholesky", **two_body} if two_body else None)
    energy = atoms.get_potential_energy()
    return atoms.calc, energy, out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("two_body")
    return {
        "dense": run(tmp_path, "dense"),
        "exact": run(tmp_path, "exact", representation="double-factorized", truncation=0.0),
        "truncated": run(tmp_path, "truncated", representation="double-factorized",
                         truncation=0.05),
    }


def terms(calc):
    return {label: complex(re, im) for label, re, im in calc.problem.hamiltonian_terms}


class TestTheFactorizedActiveSpace:
    def test_untruncated_it_is_the_dense_hamiltonian_and_energy(self, runs):
        dense, exact = terms(runs["dense"][0]), terms(runs["exact"][0])
        assert dense.keys() == exact.keys()
        assert max(abs(dense[k] - exact[k]) for k in dense) < 1e-10
        assert runs["exact"][1] == pytest.approx(runs["dense"][1], abs=1e-8)

    def test_the_truncation_moves_no_energy_by_more_than_it_states(self, runs):
        calc, energy, _ = runs["truncated"]
        report = calc.result.hamiltonian.two_body_report
        assert report["representation"] == "double-factorized"
        assert report["kept"] < report["eigenpairs"]
        from mandacaru import _native
        assert _native.energy_from_hartree(report["error_bound_ha"], "eV") <= 0.05 + 1e-12
        # The variational energy of a truncated Hamiltonian, from the same ansatz growth:
        # inside the stated bound of the dense one (the bound holds for every state).
        assert abs(energy - runs["dense"][1]) <= 0.05

    def test_readers_of_the_dense_tensor_refuse_it_by_name(self, runs):
        result = runs["exact"][0].result
        with pytest.raises(NotImplementedError, match="double-factorized"):
            result.hamiltonian.two_body
        with pytest.raises(NotImplementedError, match="double-factorized"):
            result.mp2_natural_orbitals()

    def test_the_run_log_states_the_truncation_in_its_energy_unit(self, runs):
        line = parse_output(runs["truncated"][2])["electrons"]["two-body integrals"]
        assert "; double-factorized active-space tensor, truncation 5.000e-02 eV, " in line
        assert "eigenpairs in" in line and "energy change bound" in line
        # the log is written before any force: the gap of the cut is there, no crossing yet
        assert "; smallest kept/dropped eigenvalue gap " in line
        assert "crossing of that leaf" not in line
        dense = parse_output(runs["dense"][2])["electrons"].get("two-body integrals")
        assert dense is None


class TestASavedFactorizedHamiltonian:
    """The owner (2026-11-10): "Record it in the file". The representation, the truncation
    and the bound reached travel with the Hamiltonian, and a run from the file states them."""

    @pytest.mark.parametrize("extension", ["json", "parquet"])
    def test_the_file_records_the_truncation_and_the_run_from_it_states_it(
            self, runs, tmp_path, extension):
        from mandacaru import _native
        calc = runs["truncated"][0]
        path = str(tmp_path / f"h4.{extension}")
        calc.result.save_hamiltonian(path)
        record = _native.snapshot_two_body(
            calc.context.read_snapshot(path, "mandacaru-qubit-hamiltonian"))
        report = calc.result.hamiltonian.two_body_report
        assert record["representation"] == "double-factorized"
        assert record["truncation_ev"] == pytest.approx(0.05, rel=1e-12)
        assert record["error_bound_ev"] == pytest.approx(
            _native.energy_from_hartree(report["error_bound_ha"], "eV"), rel=1e-12)
        out = str(tmp_path / f"loaded_{extension}.txt")
        Mandacaru(method="adapt-vqe", load_hamiltonian=path, pool="fermionic",
                  max_iterations=1, trace=False, txt=out).run()
        line = parse_output(out)["electrons"]["two-body integrals"]
        assert line.startswith("double-factorized active-space tensor (recorded in the loaded "
                               "Hamiltonian), truncation 5.000e-02 eV, energy change bound ")

    def test_a_dense_file_records_nothing(self, runs, tmp_path):
        from mandacaru import _native
        calc = runs["dense"][0]
        path = str(tmp_path / "h4.json")
        calc.result.save_hamiltonian(path)
        assert _native.snapshot_two_body(
            calc.context.read_snapshot(path, "mandacaru-qubit-hamiltonian")) is None


class TestTheForceOfAFactorizedModel:
    """The analytic variational force of a double-factorized model: at truncation ``0`` the
    representation drops only roundoff pairs and equals the dense model, so its force equals the
    dense force. A truncation above ``0`` has
    the exact derivative of its truncated operator at a fixed kept set (against
    the reconverged finite difference of the truncated energy: ``tests/double_factorized_force.rs``)
    on a closed-shell and an unrestricted Hartree-Fock reference, and on the subspace and device
    routes (``tests/double_factorized_routes.rs``). A PAW-LCAO supercell has the dense force at
    truncation ``0`` and raises by name for a model that drops pairs. A basis with no variational
    force at all raises for another reason, so the tests run on PAW-LCAO."""

    @staticmethod
    def h2(**two_body):
        atoms = Atoms("H2", positions=[[2.5, 2.5, 2.1], [2.5, 2.5, 2.9]], cell=[5.0] * 3)
        atoms.calc = Mandacaru(
            method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.4, active_space={"orbitals": 2},
            trace=False, optimizer={"method": "COBYLA", "maxiter": 6, "tol": 1e-6},
            parallelization={"threads": 1},
            two_body={"method": "cholesky", **two_body} if two_body else None)
        atoms.get_potential_energy()
        return atoms

    @pytest.fixture(scope="class")
    def dense_forces(self):
        """The dense H2 force, solved once for the tests below."""
        return self.h2().get_forces()

    def test_the_force_at_truncation_zero_is_the_dense_force(self, dense_forces):
        dense = dense_forces
        exact_atoms = self.h2(representation="double-factorized", truncation=0.0)
        exact = exact_atoms.get_forces()
        assert dense.shape == (2, 3)
        # the gate, 1e-9 Ha/Bohr, in eV/A
        assert exact == pytest.approx(dense, abs=5e-8)
        # a model that drops no pair with weight has no gap to report and no crossing to measure
        report = exact_atoms.calc.result.hamiltonian.two_body_report
        assert not {key for key in report if key.startswith(("truncation_gap", "crossing"))}

    def test_the_truncated_model_has_an_analytic_force(self, dense_forces):
        dense = dense_forces
        # 0.05 eV drops 129 of the 210 eigenpairs and moves the force by 4e-5 eV/A: the
        # derivative of the truncated operator stays a force of this molecule, equal and opposite
        # on the two atoms and along the bond.
        small_atoms = self.h2(representation="double-factorized", truncation=0.05)
        small = small_atoms.get_forces()
        assert small.shape == (2, 3)
        assert small.sum(axis=0) == pytest.approx(0.0, abs=1e-6)
        assert small[:, :2] == pytest.approx(0.0, abs=1e-6)
        assert small == pytest.approx(dense, abs=1e-3)
        # 5 eV truncates the leaves of the bond (energy bound 2 eV): the force is that of the
        # truncated operator, 0.18 eV/A from the dense one (the force of the dense model at the
        # same state would equal `dense`); the Rust gate is the finite difference of the
        # truncated energy at its fixed kept set (`tests/double_factorized_force.rs`).
        large_atoms = self.h2(representation="double-factorized", truncation=5.0)
        large = large_atoms.get_forces()
        assert large.sum(axis=0) == pytest.approx(0.0, abs=1e-6)
        assert abs(large - dense).max() > 1e-2
        # Both forces were taken at a kept/dropped relative gap above 1e-5 (the refusal is that
        # gap; the crossing distance is a report, not a refusal); the model reports the gap it
        # was cut at and the crossing of its smallest-gap leaf.
        for atoms in (small_atoms, large_atoms):
            report = atoms.calc.result.hamiltonian.two_body_report
            assert report["truncation_gap"] > 0.0
            assert report["crossing_rate_per_bohr"] >= 0.0
            assert report["crossing_distance_bohr"] > 0.0
            assert report["crossing_gap"] >= report["truncation_gap"] * (1 - 1e-12)
            assert report["crossing_distance_bohr"] == pytest.approx(
                report["crossing_gap"] / report["crossing_rate_per_bohr"], rel=1e-12)

    def test_an_unrestricted_reference_has_the_truncated_force(self):
        """A doublet H3 on an unrestricted reference (three active electrons, so a nonzero
        two-body density): the truncated leaves have their derivative on the unrestricted route
        too (the gate against the replay oracle is in ``tests/double_factorized_routes.rs``),
        so the force is that of the truncated operator, which a large truncation moves away from
        the dense force."""
        def doublet(**two_body):
            atoms = Atoms("H3", positions=[[2.5, 2.5, 1.7], [2.8, 2.5, 2.7], [2.5, 2.7, 3.6]],
                          cell=[5.0] * 3)
            atoms.calc = Mandacaru(
                method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.4, active_space={"orbitals": 3},
                trace=False,
                optimizer={"method": "COBYLA", "maxiter": 6, "tol": 1e-6},
                parallelization={"threads": 1},
                two_body={"method": "cholesky", **two_body} if two_body else None)
            atoms.get_potential_energy()
            return atoms

        dense = doublet().get_forces()
        exact = doublet(representation="double-factorized", truncation=0.0).get_forces()
        assert exact == pytest.approx(dense, abs=5e-8)
        atoms = doublet(representation="double-factorized", truncation=5.0)
        truncated = atoms.get_forces()
        assert truncated.shape == (3, 3)
        assert truncated.sum(axis=0) == pytest.approx(0.0, abs=1e-5)
        assert abs(truncated - dense).max() > 1e-3
        report = atoms.calc.result.hamiltonian.two_body_report
        assert report["truncation_gap"] > 0.0
        assert report["crossing_distance_bohr"] > 0.0

    @staticmethod
    def supercell(**two_body):
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.05, 0.0]],
                      cell=[[3.0, 0, 0], [0, 6.0, 0], [0, 0, 6.0]], pbc=[True, False, False])
        atoms.calc = Mandacaru(
            method="vqe", basis={"name": "PAW-LCAO", "size": "SZ"}, grid_spacing=0.25, mapping="jordan_wigner",
            kpts={"size": (2, 1, 1), "gamma": True}, crystal_orbitals="real-space",
            trace=False, optimizer={"method": "COBYLA", "maxiter": 6, "tol": 1e-6},
            parallelization={"threads": 1},
            two_body={"method": "cholesky", **two_body} if two_body else None)
        atoms.get_potential_energy()
        return atoms

    @pytest.fixture(scope="class")
    def dense_supercell(self):
        """The dense supercell with its force, solved once."""
        atoms = self.supercell()
        return atoms.get_forces()

    def test_a_paw_supercell_model_has_the_dense_force_at_truncation_zero(self, dense_supercell):
        """At a truncation of exactly 0 the model equals the dense one and the supercell's
        force is the dense route's (0 against 1e-9 Ha/Bohr in
        ``tests/double_factorized_routes.rs``)."""
        atoms = self.supercell(representation="double-factorized", truncation=0.0)
        assert atoms.calc.result.hamiltonian.two_body_report["representation"] == "double-factorized"
        assert atoms.get_forces() == pytest.approx(dense_supercell, abs=5e-8)

    def test_a_paw_supercell_model_that_truncates_has_a_force_unless_the_cut_splits_a_level(self):
        """A model that drops pairs has the analytic force of the kept model, finite and
        translation invariant to the accuracy of the unconverged state. Where the cut falls
        between two equal eigenvalues of the Cholesky matrix the kept space is not
        differentiable and the force raises by name."""
        atoms = self.supercell(representation="double-factorized", truncation=0.01)
        forces = atoms.get_forces()
        assert np.isfinite(forces).all()
        assert np.abs(forces.sum(axis=0)).max() < 1e-4
        atoms = self.supercell(representation="double-factorized", truncation=2.0)  # eV: splits a pair
        assert atoms.calc.result.hamiltonian.two_body_report["truncation_gap"] < 1e-9
        with pytest.raises(NotImplementedError, match="kept and the dropped eigenvalue"):
            atoms.get_forces()
        assert "forces" not in atoms.calc.results
