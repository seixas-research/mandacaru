# -*- coding: utf-8 -*-
# file: test/backends/test_submission.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The jobs of one measurement queue together, then are collected in order.

A rehearsal: ``fake_kingston`` compiles the circuits and the Runtime ``Batch`` and
``Estimator`` are replaced by objects that write every call to one log.  No service is
reached, nothing is queued, nothing is billed.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from mandacaru.backends.measurement import RunBudgetExceeded, chunk_labels_by_basis
from mandacaru.backends.providers import QiskitProvider

pytest.importorskip("qiskit")


class _RehearsalJob:
    """A Runtime job that only records when it is submitted, awaited and cancelled."""

    def __init__(self, estimator, index, pubs):
        self.estimator, self.index, self.pubs = estimator, index, pubs

    def result(self):
        self.estimator.log.append(("result", self.index))
        if self.estimator.fail_result == self.index:
            raise RuntimeError(f"job {self.index} failed")
        return [SimpleNamespace(data=SimpleNamespace(
                    evs=np.array([10.0 * self.index + k for k in range(len(pub[1]))]),
                    stds=np.zeros(len(pub[1])))) for pub in self.pubs]

    def cancel(self):
        self.estimator.log.append(("cancel", self.index))


class _RehearsalEstimator:
    def __init__(self, log):
        self.log, self.fail_result, self.fail_submit = log, None, None
        self.submitted, self.precisions = 0, []

    def run(self, pubs, precision=None):
        index, self.submitted = self.submitted, self.submitted + 1
        if self.fail_submit == index:
            raise RuntimeError("submission refused")
        self.precisions.append(precision)
        self.log.append(("submit", index))
        return _RehearsalJob(self, index, pubs)


@pytest.fixture(scope="module")
def fake_kingston():
    return QiskitProvider._fake_backend("fake_kingston")


@pytest.fixture
def rehearsal(monkeypatch, fake_kingston):
    """An ``ibm_*`` provider on a fake Runtime: no service, no queue, no bill."""
    log = []
    estimator = _RehearsalEstimator(log)
    made = []

    class FakeBatch:
        def __init__(self, backend, max_time=None):
            log.append(("open", backend.name))

        def __enter__(self):
            return self

        def __exit__(self, *_error):
            log.append(("close",))

    def fake_runtime_estimator(mode=None, options=None):
        made.append((mode, options))
        return estimator

    monkeypatch.setattr("qiskit_ibm_runtime.Batch", FakeBatch)
    monkeypatch.setattr("qiskit_ibm_runtime.Estimator", fake_runtime_estimator)

    def processor(**options):
        provider = QiskitProvider(device="ibm_kingston", shots=100,
                                  max_bases_per_job=1, **options)
        provider._backend, provider._estimator = fake_kingston, estimator
        return provider

    return SimpleNamespace(log=log, estimator=estimator, made=made, processor=processor)


class TestPackedJobsAreSubmittedBeforeTheFirstIsCollected:
    """The jobs of one measurement are independent: they queue together in one Runtime
    batch, and the results are read in submission order afterwards."""

    LABELS = ["ZI", "XI", "YI"]                    # three bases, one job each at limit 1

    def test_every_submission_precedes_the_first_result(self, rehearsal):
        provider = rehearsal.processor()
        values, stds = provider.expectation_values(2, [0], [], [], self.LABELS)
        assert rehearsal.log == [("open", "fake_kingston"),
                                 ("submit", 0), ("submit", 1), ("submit", 2),
                                 ("result", 0), ("result", 1), ("result", 2),
                                 ("close",)]
        # The content and its order are the sequential form's: job j holds chunk j.
        chunks = chunk_labels_by_basis(self.LABELS, 1)
        assert [values[chunk[0]] for chunk in chunks] == [0.0, 10.0, 20.0]
        assert set(values) == set(stds) == set(self.LABELS)
        assert provider.run_usage()["jobs"] == 3
        assert len(provider.jobs) == len(provider.run_jobs) == 3
        assert [job.index for job in provider.jobs] == [0, 1, 2]
        assert rehearsal.estimator.precisions == [provider.precision] * 3

    def test_the_jobs_ride_in_a_batch_that_keeps_the_options_of_each(self, rehearsal):
        provider = rehearsal.processor(estimator_options={"max_execution_time": 60})
        provider.expectation_values(2, [0], [], [], self.LABELS)
        (mode, options), = rehearsal.made
        assert options == {"max_execution_time": 60}
        assert type(mode).__name__ == "FakeBatch"

    def test_one_job_needs_no_batch(self, rehearsal):
        provider = rehearsal.processor()
        provider.expectation_values(2, [0], [], [], ["ZI"])
        assert rehearsal.log == [("submit", 0), ("result", 0)]
        assert rehearsal.made == []

    def test_a_batch_over_the_job_budget_is_refused_before_any_submission(self, rehearsal):
        provider = rehearsal.processor(run_budget={"jobs": 2})
        with pytest.raises(RunBudgetExceeded, match="jobs 3 > 2"):
            provider.expectation_values(2, [0], [], [], self.LABELS)
        assert rehearsal.log == [] and rehearsal.made == []
        assert provider.run_usage() == {"jobs": 0, "shots": 0}

    def test_a_batch_over_the_shot_budget_is_refused_before_any_submission(self, rehearsal):
        # Two jobs fit the ceiling, three do not: the sequential form would have queued two.
        one_job = rehearsal.processor(run_budget={"jobs": 1})
        one_job.expectation_values(2, [0], [], [], ["ZI"])
        per_job = one_job.run_usage()["shots"]
        rehearsal.log.clear()
        provider = rehearsal.processor(run_budget={"jobs": None, "total_shots": 2 * per_job})
        with pytest.raises(RunBudgetExceeded, match="total_shots"):
            provider.expectation_values(2, [0], [], [], self.LABELS)
        assert rehearsal.log == []
        assert provider.run_usage() == {"jobs": 0, "shots": 0}

    def test_a_failed_job_keeps_the_earlier_results_and_cancels_the_later_ones(self, rehearsal):
        provider = rehearsal.processor(run_budget={"jobs": 10})
        rehearsal.estimator.fail_result = 1
        with pytest.raises(RuntimeError, match="job 1 failed"):
            provider.expectation_values(2, [0], [], [], self.LABELS)
        assert rehearsal.log[-5:] == [("result", 0), ("result", 1),
                                      ("cancel", 1), ("cancel", 2), ("close",)]
        assert provider.completed_chunks() == 1
        # The retry submits only the two chunks still missing.
        rehearsal.estimator.fail_result = None
        rehearsal.log.clear()
        values, _stds = provider.expectation_values(2, [0], [], [], self.LABELS)
        assert [entry for entry in rehearsal.log if entry[0] == "submit"] == [("submit", 3), ("submit", 4)]
        assert set(values) == set(self.LABELS) and provider.completed_chunks() == 0

    def test_a_refused_submission_still_collects_the_jobs_already_queued(self, rehearsal):
        provider = rehearsal.processor()
        rehearsal.estimator.fail_submit = 2
        with pytest.raises(RuntimeError, match="submission refused"):
            provider.expectation_values(2, [0], [], [], self.LABELS)
        assert rehearsal.log == [("open", "fake_kingston"), ("submit", 0), ("submit", 1),
                                 ("result", 0), ("result", 1), ("close",)]
        assert provider.completed_chunks() == 2
