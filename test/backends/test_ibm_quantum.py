# -*- coding: utf-8 -*-
# file: test/test_ibm_quantum.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""IBM Quantum hardware through the Qiskit provider and the Estimator.

Everything here runs locally: the exact local estimator, a Qiskit Runtime
fake backend (the real transpile-to-processor path), and a mocked Runtime
service for the device selection.  No QPU time is ever used by the tests.
"""

import subprocess
import sys
import textwrap

import pytest

from mandacaru import Mandacaru
from mandacaru.backends.hardware import (available_devices, device_provider,
                                         get_device, is_fake_device,
                                         is_ibm_device, is_simulator,
                                         normalize_device, require_runnable,
                                         requires_shots)
from mandacaru.backends.providers import QiskitProvider, build_provider
from mandacaru.core import PauliSum
from mandacaru.units import HARTREE_TO_EV

# The classical optimizer used below, with the iteration budget and
# the convergence tolerance written out rather than left to the
# library default: a test that pins an energy should say what it was
# optimized with.
COBYLA_OPT = {"method": "COBYLA", "maxiter": 2000, "tol": 1e-12}


def _h2():
    from ase import Atoms
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    atoms.center(vacuum=3.0)
    return atoms


def _ansatz_problem(calc):
    """``(n_qubits, occupied, generators, thetas, hamiltonian)`` of a finished run.

    The five arguments a circuit provider takes, read from the calculator:
    the register, the reference determinant, the Pauli generators of the
    optimized ansatz, its angles and the qubit Hamiltonian (in Hartree).
    """
    problem = calc.problem
    hamiltonian = PauliSum({label: complex(re, im)
                            for label, re, im in problem.hamiltonian_terms},
                           num_qubits=problem.num_qubits)
    return (problem.num_qubits, list(problem.reference_qubits),
            calc.solver.ansatz.pauli_generators,
            calc.result.optimal_parameters, hamiltonian)


def _energy_from_strings(provider, n_qubits, occupied, generators, thetas, hamiltonian):
    """``<H>`` in Hartree from ``provider.expectation_values`` of its strings (the test's sum)."""
    labels = [label for label in hamiltonian.terms if set(label) != {"I"}]
    values, _errors = provider.expectation_values(n_qubits, occupied, generators, thetas, labels)
    constant = sum(complex(c).real for label, c in hamiltonian.terms.items() if set(label) == {"I"})
    return constant + sum(complex(hamiltonian.terms[label]).real * values[label] for label in labels)


def _measured_energy(calc, provider):
    """The optimized state's energy, measured through ``provider``, in eV."""
    return _energy_from_strings(provider, *_ansatz_problem(calc)) * HARTREE_TO_EV


def _isolated(code: str) -> str:
    """Run ``code`` in a fresh interpreter and return its stdout.

    Transpiling to a fake processor allocates Qiskit circuit data on Rust
    worker threads; when the same process has also driven the Braket / Cirq
    SDKs (the providers tests), a later garbage collection can spin forever
    in Qiskit's allocator freeing them.  A subprocess keeps the fake-backend
    checks out of that trap without weakening them.
    """
    run = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                         capture_output=True, text=True, timeout=600,
                         check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    return run.stdout


_H2_RUN = """
    import warnings; warnings.simplefilter("ignore")
    from ase import Atoms
    from mandacaru import Mandacaru
    from mandacaru.backends.providers import build_provider
    from mandacaru.core import PauliSum
    from mandacaru.units import HARTREE_TO_EV
    def _h2():
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        atoms.center(vacuum=3.0)
        return atoms
    atoms = _h2()
    calc = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"}, grid_spacing=0.4,
                     trace=False, profile=False, max_iterations=3)
    atoms.calc = calc
    atoms.get_total_energy()
    exact = calc.result.optimal_energy
    def ansatz_problem():
        problem = calc.problem
        hamiltonian = PauliSum({l: complex(r, i) for l, r, i in problem.hamiltonian_terms},
                               num_qubits=problem.num_qubits)
        return (problem.num_qubits, list(problem.reference_qubits),
                calc.solver.ansatz.pauli_generators,
                calc.result.optimal_parameters, hamiltonian)
    def measured_energy(provider):
        n, occupied, generators, thetas, h = ansatz_problem()
        labels = [l for l in h.terms if set(l) != {"I"}]
        values, _errors = provider.expectation_values(n, occupied, generators, thetas, labels)
        constant = sum(complex(c).real for l, c in h.terms.items() if set(l) == {"I"})
        return (constant + sum(complex(h.terms[l]).real * values[l] for l in labels)) * HARTREE_TO_EV
"""


@pytest.fixture(scope="module")
def h2_run():
    """An exact local ADAPT-VQE run on H2 (the driver keeps its ansatz)."""
    atoms = _h2()
    calc = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"}, grid_spacing=0.4,
                     trace=False, profile=False, max_iterations=3)
    atoms.calc = calc
    atoms.get_total_energy()
    return calc


class TestRegistry:
    def test_ibm_quantum_is_runnable_hardware(self):
        assert "ibm-quantum" in available_devices()
        assert require_runnable("ibm-quantum") == "ibm-quantum"
        assert requires_shots("ibm-quantum") and not is_simulator("ibm-quantum")
        assert device_provider("ibm-quantum") == "qiskit"
        assert is_ibm_device("ibm-quantum") and not is_fake_device("ibm-quantum")

    def test_named_processor_accepted_verbatim(self):
        assert normalize_device("ibm_kingston") == "ibm_kingston"
        assert normalize_device("IBM_Fez") == "ibm_fez"
        device = get_device("ibm_kingston")
        assert device.is_ibm and device.runnable and not device.simulator
        assert device.provider == "qiskit" and requires_shots("ibm_kingston")

    def test_fake_backend_is_a_local_simulator(self):
        device = get_device("fake_manila")
        assert device.is_fake and device.simulator and device.runnable
        assert device.provider == "qiskit" and not requires_shots("fake_manila")

    def test_unknown_names_still_rejected(self):
        with pytest.raises(ValueError, match="unknown device"):
            normalize_device("quantum-thing")


class TestDriverConfiguration:
    def test_hardware_requires_shots(self):
        with pytest.raises(ValueError, match="shots > 0"):
            Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                      device="ibm-quantum")
        with pytest.raises(ValueError, match="shots > 0"):
            Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"}, device="ibm_kingston",
                      trace=False)

    def test_ibm_device_configures_the_qiskit_provider(self):
        driver = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                           device="ibm_kingston", shots=1024, trace=False,
                           backend_options={"instance": "crn:x"})
        assert driver._execute_circuits is True
        provider = driver.provider
        assert isinstance(provider, QiskitProvider) and provider.name == "qiskit"
        assert provider.is_ibm_device and provider.shots == 1024
        assert provider.instance == "crn:x"
        assert provider.precision == pytest.approx(1 / 32)

    def test_exact_qiskit_path_is_unchanged(self):
        driver = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                           trace=False)
        assert driver._execute_circuits is False and driver.provider is None
        exact = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                          trace=False, execute_circuits=True)
        assert isinstance(exact.provider, QiskitProvider)
        assert exact._shots == 0 and exact.provider.shots == 0
        assert exact._execute_circuits is True

    def test_shots_refused_for_cirq(self):
        with pytest.raises(ValueError, match="Cirq currently supports exact"):
            Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                      backend_provider="cirq", shots=100, trace=False)


class TestEstimatorEnergies:
    def test_exact_local_estimator_matches_the_state_vector(self, h2_run):
        provider = build_provider("qiskit")         # shots = 0, exact
        exact = h2_run.result.optimal_energy
        assert provider.precision == 0.0
        assert _measured_energy(h2_run, provider) == pytest.approx(exact, abs=1e-9)

    def test_energy_batch_is_one_job_of_the_reference_energies(self, h2_run):
        n_qubits, occupied, _generators, _thetas, hamiltonian = _ansatz_problem(h2_run)
        doubled = PauliSum({label: 2 * c for label, c in hamiltonian.terms.items()}, num_qubits=n_qubits)
        provider = build_provider("qiskit")
        submitted = []
        run_pubs = provider._run_pubs
        provider._run_pubs = lambda pubs, bases=None: (submitted.append(len(pubs)), run_pubs(pubs, bases=bases))[1]
        (first, spread), (second, _) = provider.energy_batch(n_qubits, occupied, [hamiltonian, doubled])
        assert submitted == [2]                               # both Hamiltonians ride in one job
        assert spread == 0.0                                  # exact device: no sampling error
        assert first * HARTREE_TO_EV == pytest.approx(h2_run.result.reference_energy, abs=1e-8)
        assert second == pytest.approx(2 * first, abs=1e-12)

    def test_sampled_estimator_converges(self, h2_run):
        provider = build_provider("qiskit", shots=4096)
        energy = _measured_energy(h2_run, provider)
        assert abs(energy - h2_run.result.optimal_energy) < 0.05 * HARTREE_TO_EV

    def test_fake_processor_transpiles_and_estimates(self):
        # A fake processor carries its noise model (qiskit-aer), so the
        # tolerance is loose; the checks are the layout and the plumbing.
        out = _isolated(_H2_RUN + """
    provider = build_provider("qiskit", device="fake_manila", shots=4096)
    energy = measured_energy(provider)
    isa, observable, *_angles = provider.pub(*ansatz_problem())
    print(provider.backend().name, isa.layout is not None,
          observable.num_qubits == provider.backend().num_qubits,
          abs(energy - exact) < 0.4 * HARTREE_TO_EV)
""")
        assert out.split() == ["fake_manila", "True", "True", "True"]


    def test_statevector_refused_when_it_cannot_exist(self, h2_run):
        problem = _ansatz_problem(h2_run)[:4]
        with pytest.raises(ValueError, match="state vector"):
            build_provider("qiskit", shots=100).statevector(*problem)
        with pytest.raises(ValueError, match="state vector"):
            build_provider("qiskit", device="fake_manila").statevector(*problem)

    def test_processor_needs_shots(self, h2_run):
        with pytest.raises(ValueError, match="shots > 0"):
            _energy_from_strings(build_provider("qiskit", device="fake_manila", shots=0),
                                 *_ansatz_problem(h2_run))

    def test_physical_qubits_pin_the_layout(self):
        out = _isolated(_H2_RUN + """
    provider = build_provider("qiskit", device="fake_manila", shots=1024,
                              physical_qubits=[3, 4, 1, 2])
    isa, observable, *_angles = provider.pub(*ansatz_problem())
    # Mandacaru qubit k -> physical_qubits[k]; wire n-1-k carries qubit k.
    # (The *initial* layout is what the pin fixes; routing may permute the
    # final one, which apply_layout accounts for.)
    layout = isa.layout.initial_index_layout(filter_ancillas=True)
    print([layout[4 - 1 - k] for k in range(4)])
    energy = measured_energy(provider)
    print(abs(energy - exact) < 0.4 * HARTREE_TO_EV)
""")
        assert out.split("\n")[0] == "[3, 4, 1, 2]"
        assert out.split()[-1] == "True"
        with pytest.raises(ValueError, match="entries"):
            build_provider("qiskit", device="fake_manila", shots=1,
                           physical_qubits=[0, 1]).pub(
                4, [0, 2], [], [], __import__("mandacaru.core", fromlist=["PauliSum"]).PauliSum({"ZIII": 1.0}))

    def test_unknown_fake_backend(self):
        with pytest.raises(ValueError, match="fake backend"):
            QiskitProvider(device="fake_nowhere", shots=1).backend()


class TestDeviceSelection:
    class _Status:
        def __init__(self, operational, pending):
            self.operational, self.pending_jobs = operational, pending

    class _Backend:
        def __init__(self, name, operational=True, pending=0):
            self.name, self._status = name, TestDeviceSelection._Status(
                operational, pending)

        def status(self):
            return self._status

    class _Service:
        def __init__(self, backends):
            self._backends = {b.name: b for b in backends}
            self.calls = []

        def least_busy(self, **kwargs):
            self.calls.append(("least_busy", kwargs))
            return self._backends["ibm_fez"]

        def backend(self, name, **kwargs):
            # ``use_fractional_gates`` is part of the call now: every request
            # states whether it wants the processor's fractional instruction
            # set, because the answer changes which entangler the ansatz
            # compiles to and therefore the run's fidelity.  Recorded so the
            # tests below can pin that it is passed and what it is set to.
            self.calls.append(("backend", name, kwargs))
            return self._backends[name]

    @pytest.fixture
    def service(self, monkeypatch):
        svc = self._Service([self._Backend("ibm_kingston", pending=5),
                             self._Backend("ibm_fez", pending=1),
                             self._Backend("ibm_marrakesh", operational=False)])
        monkeypatch.setattr(QiskitProvider, "_service", lambda self: svc)
        return svc

    def test_least_busy_of_the_account(self, service):
        backend = QiskitProvider(device="ibm-quantum", shots=1).backend()
        assert backend.name == "ibm_fez"
        assert service.calls == [("least_busy",
                                  {"operational": True, "simulator": False,
                                   "use_fractional_gates": False})]

    def test_named_processor(self, service):
        assert QiskitProvider(device="ibm_kingston", shots=1).backend().name \
            == "ibm_kingston"
        assert service.calls == [("backend", "ibm_kingston",
                                  {"use_fractional_gates": False})]

    def test_fractional_gates_are_requested_when_asked_for(self, service):
        provider = QiskitProvider(device="ibm_kingston", shots=1,
                                  enable_fractional_gates=True)
        assert provider.backend().name == "ibm_kingston"
        assert service.calls == [("backend", "ibm_kingston",
                                  {"use_fractional_gates": True})]

    def test_least_busy_of_a_list_skips_non_operational(self, service):
        provider = QiskitProvider(
            device="ibm_kingston, ibm_fez, ibm_marrakesh", shots=1)
        assert provider.backend().name == "ibm_fez"
        assert provider.backend() is provider.backend()          # cached

    def test_no_operational_candidate(self, service):
        with pytest.raises(RuntimeError, match="operational"):
            QiskitProvider(device="ibm_marrakesh,ibm_marrakesh", shots=1).backend()


class TestDriversEndToEnd:
    def test_adapt_vqe_with_estimated_energies(self, h2_run):
        atoms = _h2()
        # Seeded: at 4096 shots the standard error on this Hamiltonian is
        # ~0.02 Ha per evaluation, so an unseeded comparison against the exact
        # run sits ~2 sigma from the tolerance and fails every so often.  The
        # test is about the shot-based path running end to end and landing near
        # the exact answer, not about the size of a particular noise draw.
        atoms.calc = Mandacaru(method="adapt-vqe", pool="ceo", basis={"name": "NAO-AE", "size": "SZ"},
                               grid_spacing=0.4, trace=False, profile=False,
                               max_iterations=3, device="AER_simulator",
                               shots=4096, optimizer=COBYLA_OPT,
                               backend_options={"seed": 1234})
        atoms.get_total_energy()
        provider = atoms.calc.provider
        assert isinstance(provider, QiskitProvider) and provider.seed == 1234
        assert abs(atoms.calc.result.optimal_energy
                   - h2_run.result.optimal_energy) < 0.05 * HARTREE_TO_EV

    def test_vqe_on_a_fake_ibm_backend(self):
        out = _isolated(_H2_RUN + """
    atoms = _h2()
    atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"}, grid_spacing=0.4, trace=False,
                           device="fake_manila", shots=4096,
                           optimizer={"method": "COBYLA", "maxiter": 20,
                                      "tol": 1e-12})
    atoms.get_total_energy()
    print(atoms.calc.provider.backend().name,
          abs(atoms.calc.result.optimal_energy - exact) < 0.4 * HARTREE_TO_EV)
""")
        assert out.split() == ["fake_manila", "True"]
