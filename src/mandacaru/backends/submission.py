# -*- coding: utf-8 -*-
# file: backends/submission.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Submit independent Estimator jobs together, then collect them in order.

The jobs of one measurement (the chunks of ``max_bases_per_job``) do not depend on
one another, so on a processor they are all queued before the first result is
awaited, in one Runtime **batch**: the service schedules them together and the
queue is waited once, not once per job.  The run budget is charged for every job
before the first is submitted.  A local or fake device has no queue and runs its
jobs one after another, as before.

The functions take the :class:`~mandacaru.backends.providers.QiskitProvider` they
work for; it owns the device, the Estimator, the ledger and the budget.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress

from . import providers


@contextmanager
def queue_mode(provider, batches):
    """The Estimator that submits ``batches`` (one job each).

    One job, or a local device, uses the provider's cached Estimator in job mode.
    Several jobs on a processor share one Runtime batch, opened here and closed on
    exit (a closed batch accepts no new job; the ones queued still run).  The
    Estimator inside carries the provider's ``estimator_options``, so every job
    keeps its own ``max_execution_time``.
    """
    if not (batches[1:] and provider.is_ibm_device):
        yield provider.estimator()
        return
    from qiskit_ibm_runtime import Batch, Estimator

    with Batch(backend=provider.backend()) as batch:
        yield Estimator(mode=batch, options=provider.estimator_options)


def run_batches(provider, batches, collect, handles=None) -> list:
    """Run ``batches = [(pubs, bases), ...]``, hand each result to
    ``collect(position, result)`` in submission order and return them all.

    Nothing is submitted until the whole run has been charged to the provider's
    run budget (jobs and shots of every job added up); a run that would cross it
    is refused with the ledger untouched.  On a processor every job is submitted
    before the first result is awaited.

    A job that fails is raised at its position, after the results before it have
    been handed to ``collect`` (the caller keeps them); the jobs behind it are
    cancelled, as the sequential form never submitted them.  An error while
    submitting job ``k`` leaves jobs ``0..k-1`` queued: they are collected first,
    then the error is raised.  The ledger keeps every charge, a cancelled job
    included (the conservative side).  ``handles``, when given, receives each
    submitted job.
    """
    results: list = []
    if not batches:
        return results
    provider._charge_batches(batches)
    if not provider.is_ibm_device:
        estimator = provider.estimator()
        for position, (pubs, _bases) in enumerate(batches):
            provider.last_result = providers.run_local_estimator(
                estimator, pubs, provider.precision)
            results.append(provider.last_result)
            collect(position, provider.last_result)
        return results
    submitted: list = []
    refusal = None
    with queue_mode(provider, batches) as estimator:
        for pubs, _bases in batches:
            try:
                job = estimator.run(pubs, precision=provider.precision)
            except Exception as error:
                refusal = error
                break
            submitted.append(job)
            provider.last_job = job
            provider._record_job(job)
            if handles is not None:
                handles.append(job)
        position = 0
        try:
            for position, job in enumerate(submitted):
                provider.last_result = job.result()
                results.append(provider.last_result)
                collect(position, provider.last_result)
        except BaseException:
            for pending in submitted[position:]:
                with suppress(Exception):
                    pending.cancel()
            raise
    if refusal is not None:
        raise refusal
    return results
