"""The operator pool a quantum method uses when ``pool=`` is left out.

Owner decision 2026-11-09: the growing ADAPT methods default to ``ceo`` (on the 4-cell metallic
hydrogen chain the fermionic pool stops 0.0169 eV above the exact energy (0.0196 before the
band-limited supercell of 2026-11-10); ``ceo`` reaches it). Every other quantum method keeps ``fermionic``: a fixed
ansatz and the search methods are built on the fermionic excitations, and ``ansatz="hva"``
requires it. The one table is ``METHODS[method].default_pool``; an explicit ``pool=`` wins.
"""

import pytest
from ase import Atoms

from mandacaru import Mandacaru, _native
from mandacaru.specifications import METHODS
from mandacaru.utils import parse_output

GROWING = ("adapt-vqe", "subspace-adapt-vqe")
FIXED = ("vqe", "subspace-vqe", "vasqa", "valsqa", "subspace-vasqa", "subspace-valsqa")


def build(method, **options):
    return Mandacaru(method=method, trace=False, **options)


def test_the_table_covers_every_quantum_method_and_no_classical_one():
    quantum = {name for name, capability in METHODS.items() if capability.quantum}
    assert quantum == set(GROWING) | set(FIXED)
    assert {name: METHODS[name].default_pool for name in quantum} == {
        **dict.fromkeys(GROWING, "ceo"), **dict.fromkeys(FIXED, "fermionic")}
    assert all(c.default_pool is None for c in METHODS.values() if not c.quantum)


@pytest.mark.parametrize("method", GROWING)
def test_a_growing_method_defaults_to_ceo(method):
    assert build(method)._pool == "ceo"


@pytest.mark.parametrize("method", FIXED)
def test_every_other_quantum_method_stays_fermionic(method):
    assert build(method)._pool == "fermionic"


def test_the_unspecified_method_is_adapt_vqe_with_ceo():
    assert Mandacaru(trace=False)._pool == "ceo"


@pytest.mark.parametrize("method", GROWING + FIXED)
@pytest.mark.parametrize("pool", ["fermionic", "qeb", "ceo-ovp"])
def test_an_explicit_pool_always_wins(method, pool):
    assert build(method, pool=pool)._pool == pool


@pytest.mark.parametrize("method", GROWING + FIXED)
def test_a_pool_that_keeps_the_spin_is_taken_by_single_state_methods_and_refused_by_subspace_ones(
    method,
):
    if METHODS[method].objective == "subspace":
        with pytest.raises(ValueError, match="cannot use pool"):
            build(method, pool="singlet")
    else:
        assert build(method, pool="singlet")._pool == "singlet"


def test_a_classical_method_has_no_pool_and_refuses_one():
    for method in ("rhf", "uhf", "ghf", "dft"):
        assert Mandacaru(method=method, trace=False)._pool is None
        with pytest.raises(ValueError, match="does not use"):
            Mandacaru(method=method, pool="fermionic", trace=False)


def test_the_hamiltonian_variational_ansatz_works_at_the_default_and_refuses_ceo():
    assert build("vqe", ansatz="hva")._pool == "fermionic"
    with pytest.raises(ValueError, match="HVA"):
        build("vqe", ansatz="hva", pool="ceo")
    with pytest.raises(ValueError, match="HVA"):
        build("adapt-vqe", ansatz="hva")


def test_an_unknown_pool_still_raises():
    with pytest.raises(ValueError, match="unknown native operator pool"):
        build("adapt-vqe", pool="uccsd")


def test_the_resolved_pool_reaches_the_solver_and_the_log(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="adapt-vqe", basis={"name": "NAO-AE", "size": "SZ"}, trace=False,
                           profile=False, max_iterations=1, txt=str(tmp_path / "run.log"))
    atoms.get_total_energy()
    labels = atoms.calc.problem.pool_labels
    assert labels and all(label.startswith(("CEO[", "D(")) for label in labels)
    setup = parse_output(str(tmp_path / "run.log"))["setup"]
    assert setup["pool"] == "ceo"
    assert setup["pool_class"] == _native.pool_kind("ceo") == "coupled exchange operators"


def test_the_singlet_pool_runs_through_the_calculator_and_reaches_the_log(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="adapt-vqe", pool="singlet", basis={"name": "NAO-AE", "size": "SZ"},
                           trace=False, profile=False, max_iterations=1,
                           txt=str(tmp_path / "run.log"))
    atoms.get_total_energy()
    labels = atoms.calc.problem.pool_labels
    assert labels and all(label.startswith(("SS(", "SD(")) for label in labels)
    setup = parse_output(str(tmp_path / "run.log"))["setup"]
    assert setup["pool"] == "singlet"
    assert setup["pool_class"] == _native.pool_kind("singlet")


def test_the_singlet_pool_reaches_the_end_with_the_default_profile_and_says_why_it_has_no_circuit(
    tmp_path,
):
    """Four orbitals (eight qubits, inside the default profile of twelve) give the singlet pool
    doubles whose Pauli terms do not commute, which no circuit of one rotation per term runs. The
    default profile skips such a pool, and each iteration (and the result) says why."""
    atoms = Atoms("H4", positions=[[0, 0, 0.9 * k] for k in range(4)])
    atoms.center(vacuum=3.0)
    atoms.calc = Mandacaru(method="adapt-vqe", pool="singlet", basis={"name": "NAO-AE", "size": "SZ"},
                           trace=False, max_iterations=3, txt=str(tmp_path / "run.log"))
    atoms.get_total_energy()
    assert atoms.calc.problem.num_qubits == 8
    assert atoms.calc.problem.pool_name == "singlet"
    rows = atoms.calc.result.iterations
    assert rows
    reason = atoms.calc.problem.circuit_unavailable
    assert "state vector only" in reason and "singlet" in reason
    for row in rows:
        assert row.cnot_count is None and row.depth is None
        assert row.metrics.reason == reason
    assert atoms.calc.result.metrics.reason == reason
    context = _native.Context(threads=1)
    hamiltonian = context.pauli_operator(4, [("ZIII", .3, 0.)])
    for pool in _native.OPERATOR_POOLS:
        problem = context.quantum_problem(hamiltonian, 2, (1, 1), pool=pool, sector=False)
        assert (problem.circuit_unavailable is None) == (pool != "singlet"), pool
        assert _native.pool_capabilities(pool)["circuits"] == (problem.circuit_unavailable is None)


def test_the_singlet_pool_is_refused_on_a_circuit_before_any_job():
    """Six of the ten doubles of a four-orbital singlet pool have Pauli terms that do not commute,
    so a circuit cannot run them: the constructor refuses, naming the pool."""
    for options in ({"shots": 100}, {"execute_circuits": True}):
        with pytest.raises(ValueError, match="state vector only"):
            build("adapt-vqe", pool="singlet", **options)
    assert build("adapt-vqe", pool="singlet")._pool == "singlet"
