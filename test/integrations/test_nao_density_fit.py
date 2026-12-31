# -*- coding: utf-8 -*-
# file: test/integrations/test_nao_density_fit.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The density fits of the exact exchange of an all-electron molecule through
``Mandacaru(two_body={"method": "ri-v"})`` (Coulomb metric) and ``"ri-lvl"`` (the same metric,
localized on the two atoms of a pair): the hybrid energy and force follow the pivoted-Cholesky
route (the fit and the Cholesky factors are two quadratures of the same two-electron integrals), a
compressed bond is pushed apart, the run log states the fit and the exact-exchange energy, a quantum
solver reads the fitted integrals, and a request the fit cannot serve (another basis, a pure
functional, a Cholesky tolerance) raises. A NAO crystal at Gamma takes the same fits."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.utils.logging import parse_output

BASIS = {"name": "NAO", "size": "DZP", "integration_level": 0, "points": 600}


def hydrogen(tmp_path, name, two_body=None):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.55]], cell=[8.0] * 3)
    atoms.center()
    out = str(tmp_path / f"{name}.txt")
    atoms.calc = Mandacaru(method="dft", xc="pbe0", basis=BASIS, grid_spacing=0.5, two_body=two_body,
                           trace=False, txt=out)
    return atoms, out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("density_fit")
    done = {}
    for name, two_body in (("cholesky", None), ("fit", {"method": "ri-v"}), ("local", {"method": "ri-lvl"})):
        atoms, out = hydrogen(tmp_path, name, two_body)
        done[name] = (atoms.get_potential_energy(), atoms.get_forces(), out)
    return done


@pytest.mark.parametrize("name", ["fit", "local"])
def test_the_fit_energy_and_force_follow_the_cholesky_route(runs, name):
    (e_chol, f_chol, _), (e_fit, f_fit, _) = runs["cholesky"], runs[name]
    assert e_fit == pytest.approx(e_chol, abs=5e-3)
    assert f_fit == pytest.approx(f_chol, abs=5e-2)


@pytest.mark.parametrize("name", ["fit", "local"])
def test_the_force_of_a_compressed_bond_pushes_the_atoms_apart(runs, name):
    forces = runs[name][1]
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces[0, 2] + forces[1, 2]) < 1e-6


def test_the_run_log_states_the_fit_and_the_exact_exchange_energy_of_both_routes(runs):
    fit = parse_output(runs["fit"][2])
    assert "density fit in the Coulomb metric (ri-v)" in fit["electrons"]["two-body integrals"]
    local = parse_output(runs["local"][2])
    assert "localized density fit in the Coulomb metric (ri-lvl)" in local["electrons"]["two-body integrals"]
    for name, stage in (("fit", "exact-exchange factors (density fit)"),
                        ("local", "exact-exchange factors (localized density fit)"),
                        ("cholesky", "exact-exchange factors (pair-density Cholesky)")):
        summary = parse_output(runs[name][2])["summary"]
        assert float(summary["exact_exchange_energy_eV"]) < -1.0
        assert stage in open(runs[name][2]).read()
    # the fits and the factors build the same exchange of the same state, to the fit error
    for name in ("fit", "local"):
        assert (float(parse_output(runs[name][2])["summary"]["exact_exchange_energy_eV"])
                == pytest.approx(float(parse_output(runs["cholesky"][2])["summary"]["exact_exchange_energy_eV"]), abs=5e-2))


@pytest.mark.parametrize("method", ["ri-v", "ri-lvl"])
def test_a_fit_needs_the_all_electron_basis(method):
    with pytest.raises(ValueError, match="NAO"):
        Mandacaru(method="dft", xc="pbe0", basis="STO-3G", two_body={"method": method})


@pytest.mark.parametrize("method", ["ri-v", "ri-lvl"])
def test_a_fit_of_a_pure_functional_raises_since_it_has_no_exact_exchange(method):
    for xc in ("pbe", "r2scan", None):
        with pytest.raises(ValueError, match="exact exchange"):
            Mandacaru(method="dft", xc=xc, basis=BASIS, two_body={"method": method})


def test_a_quantum_solver_reads_the_fitted_integrals():
    """VQE on H2 builds its Hamiltonian from the fit factors: the energy follows the Cholesky one."""
    energy = {}
    for name, two_body in (("cholesky", None), ("ri-v", {"method": "ri-v"}), ("ri-lvl", {"method": "ri-lvl"})):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8.0] * 3)
        atoms.center()
        atoms.calc = Mandacaru(method="vqe", basis=BASIS, grid_spacing=0.5, two_body=two_body, trace=False)
        energy[name] = atoms.get_potential_energy()
    assert energy["ri-v"] == pytest.approx(energy["cholesky"], abs=5e-3)
    assert energy["ri-lvl"] == pytest.approx(energy["cholesky"], abs=5e-3)


@pytest.mark.parametrize("method", ["ri-v", "ri-lvl"])
def test_the_leaves_of_a_fit_feed_the_double_factorized_representation(method):
    """The fit's factors stand where the Cholesky vectors stand: the double-factorized model built
    from them has the energy of the same fit's dense model, and of the Cholesky one to the fit error."""
    energy = {}
    for name, two_body in (("cholesky", {"representation": "double-factorized", "truncation": 0.0}),
                           ("dense", {"method": method}),
                           ("factorized", {"method": method, "representation": "double-factorized", "truncation": 0.0})):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8.0] * 3)
        atoms.center()
        atoms.calc = Mandacaru(method="vqe", basis=BASIS, grid_spacing=0.5, two_body=two_body, trace=False)
        energy[name] = atoms.get_potential_energy()
    assert energy["factorized"] == pytest.approx(energy["dense"], abs=1e-5)
    assert energy["factorized"] == pytest.approx(energy["cholesky"], abs=5e-3)


def test_the_fit_refuses_a_cholesky_tolerance_and_unknown_settings():
    for bad in ({"method": "ri-v", "tolerance": 1e-4}, {"method": "ri-v", "threshold": 0.0},
                {"method": "ri-lvl", "tolerance": 1e-4}, {"method": "cholesky", "threshold": 1e-4}):
        with pytest.raises(ValueError):
            Mandacaru(method="dft", xc="pbe0", basis=BASIS, two_body=bad)


CRYSTAL_BASIS = {"name": "NAO", "size": "SZ", "integration_level": 0, "points": 600}
FEW = [[0, 1.5], [1, 1.5]]  # few auxiliary functions keep a Poisson solve per function cheap


def hydrogen_crystal(fit=None):
    bohr = 0.529177210903  # the cell and the compressed bond of the Rust crystal tests, in Bohr
    atoms = Atoms("H2", positions=[[2.5 * bohr, 2.5 * bohr, 1.6 * bohr], [2.5 * bohr, 2.5 * bohr, 3.4 * bohr]], cell=[5.0 * bohr] * 3, pbc=True)
    atoms.calc = Mandacaru(method="dft", xc="pbe0", basis=CRYSTAL_BASIS, kpts=(1, 1, 1), two_body=fit, trace=False)
    return atoms


@pytest.mark.parametrize("method", ["ri-v", "ri-lvl"])
def test_a_crystal_fit_follows_the_pair_route_of_the_exact_exchange(method):
    """The Gamma supercell route of a NAO crystal takes the fits: the energy of the pair route is kept to a few
    microhartree at a few auxiliary functions (the fit of the pair densities is the only change)."""
    dense = hydrogen_crystal().get_potential_energy()
    fitted = hydrogen_crystal({"method": method, "extra": FEW}).get_potential_energy()
    assert abs(fitted - dense) < 1e-4 * 27.211386


def test_the_force_of_a_compressed_hydrogen_crystal_fit_pushes_the_atoms_apart():
    forces = hydrogen_crystal({"method": "ri-v", "extra": [[1, 1.5]]}).get_forces()
    assert forces[1, 2] > 0.5 and forces[0, 2] < -0.5
    assert abs(forces[:, 2].sum()) < 1e-6 and np.abs(forces[:, :2]).max() < 1e-6


def h2_vqe(two_body, **options):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="vqe", basis=BASIS, grid_spacing=0.5, two_body=two_body, trace=False, **options)
    return atoms


def test_the_ri_leaves_of_the_double_factorized_hamiltonian_are_fewer_and_measured_in_fewer_bases():
    """RI-V factors stand in the first factorization: H2 (DZP) keeps fewer leaves than the Cholesky
    vectors at the same truncation, the factorized measurement takes one basis per leaf plus one,
    and the energy follows the Cholesky model to the fit error."""
    done = {}
    for name, method in (("cholesky", None), ("ri-v", "ri-v")):
        two_body = {"representation": "double-factorized", "truncation": 1e-2}
        if method:
            two_body["method"] = method
        atoms = h2_vqe(two_body)
        energy = atoms.get_potential_energy()
        model = atoms.calc.result.hamiltonian
        done[name] = (energy, model.two_body_report, model.problem(measurement="double-factorized").factorized_measurement)
    for _, report, plan in done.values():
        assert 0 < report["leaves"] and plan["bases"] == report["leaves"] + 1
        assert report["error_bound_ha"] <= 1e-2 / 27.211386 + 1e-12
    assert done["ri-v"][1]["leaves"] < done["cholesky"][1]["leaves"]
    assert done["ri-v"][2]["bases"] < done["cholesky"][2]["bases"]
    assert done["ri-v"][0] == pytest.approx(done["cholesky"][0], abs=5e-3)


class Landscape:
    """Stands for the SDK: Pauli expectations that vary smoothly with the angles, no state vector."""

    def __init__(self):
        self.calls = 0

    def __call__(self, n_qubits, occupied, requests, max_bases_per_job=None):
        self.calls += 1
        return [({label: 0.1 for label in labels}, dict.fromkeys(labels, 0.0)) for _g, _t, labels in requests]


def test_a_shot_run_of_the_ri_double_factorized_hamiltonian_builds_no_state_vector_and_little_memory():
    """The leaves of a fit leave the shot path polynomial: the run asks the device for numbers, never
    for a state vector, and the native allocation stays far under the state of its qubits."""
    two_body = {"method": "ri-v", "representation": "double-factorized", "truncation": 1e-2}
    atoms = h2_vqe(two_body, shots=64, backend_provider="qiskit", max_iterations=1,
                   optimizer={"method": "COBYLA", "maxiter": 2, "maxfev": 4})
    landscape = Landscape()
    atoms.calc.provider.expectation_batch = landscape

    def statevector(*args, **kwargs):
        raise AssertionError("a shot-based run asked the SDK for a state vector")

    atoms.calc.provider.statevector = statevector
    atoms.calc.run()
    assert atoms.calc.problem.register_free
    assert landscape.calls > 0
    assert atoms.calc.context.memory_peak_bytes < 400 * 10 ** 6


SEARCH_OPTIONS = {"vqe": {}, "adapt-vqe": {}, "vasqa": {"max_steps": 60, "max_length": 6, "seed": 1},
                  "valsqa": {"max_steps": 60, "max_length": 6, "seed": 1}}


def stretched_hydrogen(method, two_body):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.2]], cell=[8.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method=method, basis=BASIS, grid_spacing=0.5, two_body=two_body, trace=False,
                           active_space={"orbitals": 3}, **SEARCH_OPTIONS[method])
    return atoms.get_potential_energy(), atoms.calc.result


@pytest.mark.parametrize("fit", ["ri-v", "ri-lvl"])
@pytest.mark.parametrize("method", sorted(SEARCH_OPTIONS))
def test_every_variational_method_reads_the_fit_and_its_factorization(method, fit):
    """The fit's active-space integrals feed VQE, ADAPT-VQE, VASQA and VALSQA: the energy of the
    double-factorized model at truncation 0 is the energy of the same fit's dense model."""
    dense, _ = stretched_hydrogen(method, {"method": fit})
    factorized, result = stretched_hydrogen(
        method, {"method": fit, "representation": "double-factorized", "truncation": 0.0})
    assert result.hamiltonian.two_body_report["representation"] == "double-factorized"
    assert factorized == pytest.approx(dense, abs=1e-6)
    reference, _ = stretched_hydrogen(method, None)
    assert dense == pytest.approx(reference, abs=5e-3)


def lithium_hydride(two_body):
    atoms = Atoms("LiH", positions=[[0, 0, 0], [0, 0, 2.4]], cell=[10.0] * 3)
    atoms.center()
    atoms.calc = Mandacaru(method="adapt-vqe", basis={**BASIS, "energy_shift": None},
                           grid_spacing=0.5, two_body=two_body, trace=False,
                           active_space={"frozen": 1, "orbitals": 4})
    return atoms.get_potential_energy(), atoms.calc.result


def test_adapt_vqe_on_the_double_factorized_hamiltonian_follows_the_dense_run():
    """End to end: ADAPT-VQE of stretched LiH on the factorized model of the RI-V fit, truncated at
    0.01 eV, grows the same ansatz as on the dense model and ends within the truncation bound."""
    dense, dense_result = lithium_hydride({"method": "ri-v"})
    cut, cut_result = lithium_hydride(
        {"method": "ri-v", "representation": "double-factorized", "truncation": 1e-2})
    report = cut_result.hamiltonian.two_body_report
    assert report["kept"] < report["eigenpairs"]
    assert cut == pytest.approx(dense, abs=report["error_bound_ha"] * 27.211386 + 1e-6)
    # The same operators; the two of a degenerate pi pair tie, so their order is round-off's.
    assert sorted(cut_result.architecture) == sorted(dense_result.architecture)
