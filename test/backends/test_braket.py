# -*- coding: utf-8 -*-
# file: test/test_braket_aws.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Amazon Braket compatibility: the shot-based, QPU-runnable execution path.

A real QPU never returns a state vector -- it returns *samples*.  These tests pin
the consequences:

* Braket **rejects** the ``StateVector`` result type whenever ``shots > 0``, so
  the exact path is simulator-only and the driver must say so clearly;
* the shot path assembles ``<H>`` from qubit-wise-commuting measurement groups
  and converges to the exact energy as ``1/sqrt(shots)``;
* naming a Braket device configures the provider (and an AWS device carries its
  ARN), while a QPU without ``shots`` is refused up front rather than at
  submission time.

Everything runs on Braket's **local** simulator, which is the same code path a
QPU takes (shots in, counts out) -- only the device differs.  Nothing here
contacts AWS or costs money.
"""

from __future__ import annotations

import re

import pytest

from mandacaru import Mandacaru
from mandacaru.backends.hardware import (available_devices, device_arn,
                                         device_provider, get_device,
                                         is_aws_device, is_simulator,
                                         normalize_device, require_runnable,
                                         requires_shots)
from mandacaru.backends.measurement import (pauli_expectation_from_counts,
                                            qubit_wise_commuting_groups,
                                            qwc_partition,
                                            shot_noise_estimate)
from mandacaru.backends.providers import build_provider, provider_available
from mandacaru.core import PauliSum

braket_only = pytest.mark.skipif(not provider_available("braket"),
                                 reason="amazon-braket-sdk not installed")




# --------------------------------------------------------------------------- #
# Qubit-wise-commuting grouping (provider independent).
# --------------------------------------------------------------------------- #

class TestQubitWiseCommuting:
    @pytest.mark.parametrize("a,b,expected", [
        ("ZZ", "ZI", True),        # same letter where both act
        ("XI", "IZ", True),        # disjoint support
        ("XX", "ZZ", False),       # different letters on the same qubits
        ("XZ", "XX", False),
        ("II", "XY", True),
    ])
    def test_pairwise_rule(self, a, b, expected):
        # the engine's grouping (execution::qwc) is the rule: two strings share one basis
        assert (len(qwc_partition([a, b])) == 1) is expected

    def test_the_basis_of_a_group_is_the_letter_each_member_needs(self):
        ((basis, members),) = qwc_partition(["ZII", "IXI", "IIY"])
        assert basis == "ZXY" and sorted(members) == [0, 1, 2]
        ((basis, _),) = qwc_partition(["ZZI", "ZII"])
        assert basis == "ZZI"
        assert len(qwc_partition(["XI", "ZI"])) == 2      # not qubit-wise commuting: two bases

    def test_grouping_covers_every_term_exactly_once(self):
        pauli = PauliSum({"II": -1.0, "ZI": 0.3, "IZ": -0.2, "ZZ": 0.1,
                          "XX": 0.05, "YY": -0.05, "XI": 0.02})
        groups, identity = qubit_wise_commuting_groups(pauli)
        assert identity == pytest.approx(-1.0)
        seen = [label for _basis, payload in groups for label, _c in payload]
        assert sorted(seen) == sorted(l for l in pauli.terms if set(l) != {"I"})
        # Every group really is simultaneously measurable.
        for basis, payload in groups:
            for label, _c in payload:
                assert all(m == "I" or m == b for m, b in zip(label, basis))


    def test_expectation_from_counts(self):
        # |00> in the Z basis: <ZI> = <IZ> = <ZZ> = +1.
        counts = {"00": 1000}
        assert pauli_expectation_from_counts("ZI", counts) == pytest.approx(1.0)
        assert pauli_expectation_from_counts("ZZ", counts) == pytest.approx(1.0)
        # |01>: <IZ> = -1, <ZZ> = -1, identity is always +1.
        counts = {"01": 1000}
        assert pauli_expectation_from_counts("IZ", counts) == pytest.approx(-1.0)
        assert pauli_expectation_from_counts("ZZ", counts) == pytest.approx(-1.0)
        assert pauli_expectation_from_counts("II", counts) == pytest.approx(1.0)

    def test_shot_noise_estimate_scales_as_inverse_sqrt(self):
        pauli = PauliSum({"II": -1.0, "ZI": 0.3, "XX": 0.4})
        assert shot_noise_estimate(pauli, 100) == pytest.approx(
            2.0 * shot_noise_estimate(pauli, 400), rel=1e-9)


# --------------------------------------------------------------------------- #
# Device registry: AWS Braket entries.
# --------------------------------------------------------------------------- #

class TestDeviceRegistry:
    def test_braket_devices_are_registered(self):
        for name in ("braket-local", "braket-sv1", "braket-ionq-aria",
                     "braket-iqm-garnet", "braket-rigetti-ankaa"):
            assert name in available_devices()
            assert device_provider(name) == "braket"

    def test_managed_simulators_and_qpus_are_classified(self):
        assert is_simulator("braket-sv1") is True
        assert is_simulator("braket-ionq-aria") is False
        assert is_aws_device("braket-sv1") is True
        assert is_aws_device("braket-local") is False
        # Every AWS device carries the ARN the SDK needs.
        assert device_arn("braket-sv1").startswith("arn:aws:braket")
        assert device_arn("braket-local") is None

    def test_qpus_require_shots(self):
        assert requires_shots("braket-ionq-aria") is True
        assert requires_shots("braket-sv1") is False
        assert requires_shots("AER_simulator") is False

    def test_raw_arn_is_accepted(self):
        arn = "arn:aws:braket:us-east-1::device/qpu/ionq/Aria-1"
        assert normalize_device(arn) == "braket-ionq-aria"
        # An ARN this build does not know by name still resolves, as a QPU.
        future = "arn:aws:braket:eu-west-2::device/qpu/vendor/Future-9"
        assert normalize_device(future) == future
        device = get_device(future)
        assert device.is_aws and not device.simulator
        assert requires_shots(future) is True

    def test_braket_devices_are_runnable(self):
        for name in ("braket-local", "braket-sv1", "braket-ionq-aria"):
            assert require_runnable(name) == normalize_device(name)
        # ibm-quantum is runnable too (Qiskit Runtime), shots required.
        assert require_runnable("ibm-quantum") == "ibm-quantum"
        assert requires_shots("ibm-quantum") is True

    def test_unknown_device_rejected(self):
        with pytest.raises(ValueError, match="unknown device"):
            normalize_device("some-quantum-thing")


# --------------------------------------------------------------------------- #
# Provider: AWS targeting and the shot-based energy.
# --------------------------------------------------------------------------- #

@braket_only
class TestBraketProvider:
    def test_local_vs_aws_targeting(self):
        local = build_provider("braket", device="braket_sv")
        assert local.is_aws_device is False
        aws = build_provider("braket",
                             device=device_arn("braket-ionq-aria"), shots=100)
        assert aws.is_aws_device is True
        # Constructing the provider must not contact AWS -- only device() does.
        assert aws._device is None

    def test_options_are_not_cached_across_instances(self):
        a = build_provider("braket", shots=100)
        b = build_provider("braket", shots=200)
        assert a is not b and a.shots == 100 and b.shots == 200

    @braket_only
    def test_the_local_simulator_counts_are_read_in_rust(self):
        """A determinant is read exactly from its counts: ``<Z>`` is -1 on the occupied qubit."""
        provider = build_provider("braket", device="braket_sv", shots=50)
        values, errors = provider.expectation_values(2, [0], [], [], ["ZI", "IZ"])
        assert values == {"ZI": -1.0, "IZ": 1.0} and errors == {"ZI": 0.0, "IZ": 0.0}


    def test_braket_itself_rejects_statevector_with_shots(self):
        """The upstream constraint the message above reports, pinned directly."""
        from braket.circuits import Circuit
        from braket.devices import LocalSimulator
        circuit = Circuit().h(0).cnot(0, 1)
        circuit.state_vector()
        with pytest.raises(ValueError, match="StateVector"):
            LocalSimulator().run(circuit, shots=100)






# --------------------------------------------------------------------------- #
# Driver wiring.
# --------------------------------------------------------------------------- #

@braket_only
class TestDriverOnBraket:
    def test_naming_a_braket_device_selects_the_provider(self):
        driver = Mandacaru(method="adapt-vqe", device="braket-local")
        assert driver.provider.name == "braket"
        assert driver._execute_circuits is True

    def test_aws_device_is_passed_to_the_provider_by_arn(self):
        driver = Mandacaru(method="adapt-vqe", device="braket-sv1")
        assert driver.provider.device_spec == device_arn("braket-sv1")
        assert driver.provider.is_aws_device is True

    def test_a_verified_run_on_the_local_simulator_reads_every_basis_through_the_verifier(self, tmp_path):
        """The key the Braket provider reads a basis under is the key the executor settles it by.

        Several executor calls run on Braket's local simulator with ``symmetry_verification=True``.
        The executor refuses to price an energy basis the verifier has no count for, so a run that
        finishes read every basis it priced under the circuit it asked for; the noiseless simulator
        returns only strings of the reference's symmetry, so every shot is kept."""
        from ase import Atoms

        out = tmp_path / "output.txt"
        atoms = Atoms("H2", positions=[[3, 3, 2.63], [3, 3, 3.37]], cell=[6.0, 6.0, 6.0])
        atoms.calc = Mandacaru(method="vqe", basis={"name": "NAO-AE", "size": "SZ"}, atomic_units=True,
                               device="braket-local", shots=200, symmetry_verification=True,
                               optimizer={"method": "COBYLA", "maxiter": 3}, txt=str(out))
        atoms.get_potential_energy()
        line = next(row for row in out.read_text().splitlines() if "symmetry_verification:" in row)
        kept, shots, verified, read = (int(n) for n in re.search(
            r"kept (\d+) of (\d+) shots .* in (\d+) of (\d+) bases read", line).groups())
        assert kept == shots and verified > 0 and read >= verified
        assert atoms.calc.result.energy_error > 0

    def test_qpu_without_shots_is_refused_up_front(self):
        with pytest.raises(ValueError, match="shots > 0"):
            Mandacaru(method="adapt-vqe", device="braket-ionq-aria")
        # ... and accepted with shots.
        driver = Mandacaru(method="adapt-vqe", device="braket-ionq-aria",
                           shots=1000)
        assert driver._shots == 1000
        assert driver.provider.shots == 1000

    def test_shots_require_a_shot_capable_provider(self):
        with pytest.raises(ValueError, match="Cirq currently supports exact"):
            Mandacaru(method="adapt-vqe", backend_provider="cirq", shots=100)

    def test_shots_imply_circuit_execution(self):
        driver = Mandacaru(method="adapt-vqe", backend_provider="braket",
                           shots=256)
        assert driver._execute_circuits is True
        assert driver.provider.shots == 256
