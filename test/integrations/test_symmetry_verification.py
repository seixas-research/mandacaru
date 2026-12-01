"""``symmetry_verification=True``: what the constructor accepts.

The post-selection itself is Rust and is pinned in
``crates/mandacaru-core/tests/quantum/symmetry_verification.rs``. This pins the option Python
owns: a boolean, off by default, and refused by name wherever there are no bit strings to
post-select (a state-vector run, a classical method, a tapered register, the Estimator of a Qiskit
device), before any job is queued.
"""
import pytest

from mandacaru import Mandacaru, _native


def test_the_option_is_refused_where_there_are_no_bit_strings_to_post_select():
    with pytest.raises(TypeError, match="symmetry_verification must be True or False"):
        Mandacaru(method="vqe", shots=100, symmetry_verification="yes")
    with pytest.raises(ValueError, match=r"symmetry_verification=True post-selects .*shots=0"):
        Mandacaru(method="vqe", symmetry_verification=True)
    with pytest.raises(ValueError, match="does not combine with taper=True"):
        Mandacaru(method="vqe", shots=100, taper=True, symmetry_verification=True)
    with pytest.raises(ValueError, match="does not use: symmetry_verification"):
        Mandacaru(method="rhf", symmetry_verification=True)
    with pytest.raises(NotImplementedError, match="cannot measure counts"):
        Mandacaru(method="vqe", shots=100, symmetry_verification=True)


def test_a_sampling_executor_must_declare_its_verifier_and_a_broken_one_is_not_ignored():
    """An executor that takes shots reads bit strings: without a ``verifier`` attribute it is
    refused by name (never run unverified), and an error other than a missing attribute is raised."""
    context = _native.Context(threads=1)
    problem = context.quantum_problem(
        context.pauli_operator(4, [("ZIII", .3, 0.)]), 2, (1, 0), sector=True)

    class Sampling:
        shots = 100

        def __call__(self, requests):
            raise LookupError("the device was reached")

    class Declared(Sampling):
        verifier = None

    class Broken(Sampling):
        @property
        def verifier(self):
            raise RuntimeError("the verifier is broken")

    with pytest.raises(ValueError, match="declares no `verifier` attribute"):
        problem.solve(trotter=True, executor=Sampling())
    with pytest.raises(RuntimeError, match="the verifier is broken"):
        problem.solve(trotter=True, executor=Broken())
    with pytest.raises(LookupError, match="the device was reached"):
        problem.solve(trotter=True, executor=Declared())
