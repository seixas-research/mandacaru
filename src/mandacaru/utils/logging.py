# -*- coding: utf-8 -*-
# file: utils/logging.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""Structured runtime logging for every method (the ``output.txt`` protocol).

All block layout rendering, table alignment, and log parsing live in Rust
(``mandacaru_engine::run_log::{render, parse}`` via :class:`~mandacaru._native.RunLogRenderer`
and :func:`~mandacaru._native.run_log_parse`). This module is a thin stream/file-handle
facade that manages per-path step counters, stdout routing, and live flushing.
"""

from __future__ import annotations

import contextlib
from datetime import datetime
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Iterable, Sequence

from .. import _native

if TYPE_CHECKING:
    from .._native import MeanField
    from ..workflows.quantum_echoes import EchoSpectrum, QuantumEchoesResult
    from ..workflows.nested_otoc import NestedOTOCResult, OTOCSpectrum

_BANNER = "=" * 72
INDENT = "    "
DETAILED_LOG_MAX_QUBITS = 20
MARKER = "*"
MARKED = f" {MARKER}"
UNMARKED = " " * len(MARKED)
STDOUT = "<stdout>"

_LOG_STEPS: dict[str, int] = {}
_R = _native.RunLogRenderer


def _is_stdout(target) -> bool:
    return str(target) == STDOUT


def _targets(path) -> tuple[str, ...]:
    if path is None:
        return ()
    names = (path,) if isinstance(path, (str, os.PathLike)) else tuple(path)
    # A rank of a group other than the first writes nothing, to the file or to the terminal: the
    # native predicate is the one owner of that rule.
    quiet = not _native.writes_output()
    return tuple(os.devnull if quiet else os.fspath(name) for name in names)


def _key(target) -> str:
    return target if _is_stdout(target) else os.path.abspath(str(target))


@contextlib.contextmanager
def _open_target(target, mode: str = "a"):
    if _is_stdout(target):
        yield sys.stdout
        sys.stdout.flush()
    else:
        with open(target, mode, encoding="utf-8") as fh:
            yield fh


def _write_lines(path, lines: Iterable[str]) -> None:
    lines = list(lines)
    for target in _targets(path):
        with _open_target(target) as fh:
            for line in lines:
                fh.write(line + "\n")


def log_steps(path) -> int:
    """How many blocks this process has written to ``path`` (0 = none yet)."""
    return max((int(_LOG_STEPS.get(_key(t), 0)) for t in _targets(path)), default=0)


def live_targets(path, trace: bool, *, append: bool | None = None) -> tuple:
    """``(path, append, echo)`` of ``Context.live_progress``: the log file a running step's rows
    go to, whether the step appends to it, and the terminal of ``trace=True``."""
    return path and os.fspath(path), bool(log_steps(path) if append is None else append), sys.stdout if trace else None


def reset_log(path: str | None = None) -> None:
    """Forget the step counter of ``path`` (or of every path when ``None``)."""
    if path is None:
        _LOG_STEPS.clear()
    else:
        for target in _targets(path):
            _LOG_STEPS.pop(_key(target), None)


def _pbc_text(pbc) -> str:
    return _R.pbc_text(pbc)


def _magmom_text(magmoms) -> str:
    return _R.magmom_text(magmoms)


class Logger:
    """Append-only writer for the ``output.txt`` protocol, shared by every method."""

    ITERATION_OPERATOR_MAX_CHARS = 80

    def __init__(self, path: str = "output.txt", n_qubits: int | None = None,
                 log_pool: bool = False, append: bool | None = None,
                 banner: bool = True, advance_step: bool = True):
        self.n_qubits = None if n_qubits is None else int(n_qubits)
        self.detailed = (self.n_qubits is None
                         or self.n_qubits <= DETAILED_LOG_MAX_QUBITS)
        self.log_pool = bool(log_pool)
        self._table_open = False
        self._has_expr = False
        self._has_sigma = False
        self._previous_energy: float | None = None
        self._thresholds: dict[str, float | None] = {"grad": None, "dE": None}
        self._scf_spin = False
        self._scf_timed = True
        self._scf_widths: list[int] = []

        targets = _targets(path)
        if not targets:
            raise ValueError("Logger needs a destination: a file "
                             "path, logging.STDOUT, or several of them")
        self.targets = targets
        self.path = targets[0]

        keys = [_key(target) for target in targets]
        for key in keys:
            if not _is_stdout(key) and not os.path.exists(key):
                _LOG_STEPS.pop(key, None)
        file_keys = [key for key in keys if not _is_stdout(key)]
        step_keys = file_keys or keys
        current = max((_LOG_STEPS.get(key, 0) for key in step_keys), default=0)
        if advance_step:
            step = current + 1
        elif current > 0:
            step = current
        else:
            step = 1
        if append is None:
            append = (not advance_step) or step > 1
        for key in keys:
            parent = "" if _is_stdout(key) else os.path.dirname(key)
            if parent:
                os.makedirs(parent, exist_ok=True)

        self._sinks: list[tuple[Any, bool]] = []
        fresh = []
        for target in targets:
            if _is_stdout(target):
                self._sinks.append((sys.stdout, False))
                continue
            fh = open(target, "a" if append else "w", encoding="utf-8")
            self._sinks.append((fh, True))
            if fh.tell() == 0:
                fresh.append(fh)
        self.step = step
        if advance_step:
            for key in keys:
                _LOG_STEPS[key] = step
        if bool(fresh) and banner:
            from . import banner as _banner
            self._write(fresh, _banner.lines())
        elif advance_step and step > 1:
            self._emit("")

    @staticmethod
    def _write(handles, lines: Iterable[str]) -> None:
        lines = list(lines)
        for fh in handles:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()

    def _emit(self, *lines: str) -> None:
        self._write([fh for fh, _owned in self._sinks], lines)

    def write_system(self, symbols: Sequence[str] | None = None,
                     positions=None, cell=None, pbc=None, magmoms=None,
                     units: str = "Angstrom", title: str = "Mandacaru run",
                     extra: dict | None = None) -> None:
        """Write the ``[SYSTEM]`` block: this step's geometry, cell and spins."""
        syms = None if symbols is None else [str(s) for s in symbols]
        self._emit(*_R.system(
            self.step, title, units, symbols=syms, positions=positions,
            cell=cell, pbc=pbc, magmoms=magmoms, extra=extra,
        ))

    def write_basis(self, fields: dict, tables: dict | None = None) -> None:
        """Write the ``[BASIS]`` block: the single-particle basis that ran."""
        self._emit(*_R.fields_and_tables("BASIS", fields, tables))

    def write_tabled(self, section: str, fields: dict, tables: dict | None = None) -> None:
        """Write a ``[SECTION]`` of ``KEY: value`` lines followed by its tables (``ACTIVE SPACE``, ``EMBEDDING``)."""
        self._emit(*_R.fields_and_tables(section, fields, tables))

    def write_electrons(self, fields: dict) -> None:
        """Write the ``[ELECTRONS]`` block: how the electronic problem was posed."""
        self._emit(*_R.electrons(fields, self.n_qubits, self.detailed))

    def write_optimizer_setup(self, optimizer_method: str,
                              reference_energy: float, energy_unit: str = "eV",
                              convergence=None,
                              max_iterations: int | None = None,
                              start_energy: float | None = None,
                              extra: dict | None = None,
                              gradient_method: str | None = None,
                              gradient_formula: str | None = None,
                              gradient_units: str | None = None,
                              lineage: dict | None = None) -> None:
        """Write the classical optimizer and the pre-loop (reference) results."""
        self._previous_energy = float(
            reference_energy if start_energy is None else start_energy
        )
        lines, grad_th, de_th = _R.optimizer_setup(
            optimizer_method, float(reference_energy), energy_unit,
            convergence=convergence, max_iterations=max_iterations,
            extra=extra, gradient_method=gradient_method,
            gradient_formula=gradient_formula, gradient_units=gradient_units,
            lineage=lineage,
        )
        if convergence is not None:
            self._thresholds = {"grad": grad_th, "dE": de_th}
        self._emit(*lines)

    def write_iteration(self, iteration: int, pool_operators: Sequence,
                        gradients: Iterable[float], selected_index: int,
                        expressivity: float | None, energy: float,
                        num_parameters: int, energy_unit: str = "eV",
                        metrics: Any = None,
                        optimizer_steps: int | None = None,
                        energy_error: float | None = None,
                        pool_index: int | None = None) -> None:
        """Append one row describing this ADAPT iteration."""
        grads = [float(g) for g in gradients]
        selected = pool_operators[selected_index]
        thresholds = getattr(self, "_thresholds", None) or {}
        grad_th = thresholds.get("grad")
        de_th = thresholds.get("dE")

        if not self._table_open:
            self._has_expr = expressivity is not None
            self._has_sigma = energy_error is not None
            self._emit(*_R.iteration_heading(
                energy_unit, self._has_expr, self._has_sigma, grad_th, de_th,
            ))
            self._table_open = True

        energy_f = float(energy)
        pool_entries = (
            [(str(op.label), g) for op, g in zip(pool_operators, grads)]
            if self.log_pool else []
        )
        lines = _R.iteration_row(
            int(iteration), datetime.now().strftime("%H:%M:%S"),
            energy_f, self._previous_energy, grads[selected_index],
            grad_th, de_th, energy_unit, self._has_expr, self._has_sigma,
            None if expressivity is None else float(expressivity),
            None if energy_error is None else float(energy_error),
            optimizer_steps,
            getattr(metrics, "cnot_count", None),
            getattr(metrics, "depth", None),
            getattr(metrics, "num_1q_gates", None),
            str(selected.label), self.detailed,
            selected_index if pool_index is None else int(pool_index),
            self.log_pool, pool_entries, selected_index,
        )
        self._previous_energy = energy_f
        self._emit(*lines)

    def write_chain_step(self, step: int, length: int,
                         energy: float, delta_energy: float,
                         current_energy: float, log_acceptance: float,
                         accepted: bool, energy_unit: str = "eV",
                         action: str = "") -> None:
        """Append one row of the ``[MARKOV CHAIN]`` table (VASQA)."""
        if not self._table_open:
            self._emit(*_R.chain_heading(energy_unit))
            self._table_open = True
        self._emit(*_R.chain_row(
            int(step), datetime.now().strftime("%H:%M:%S"),
            int(length), float(energy), float(delta_energy),
            float(current_energy), float(log_acceptance),
            bool(accepted), energy_unit, str(action),
        ))

    def write_summary(self, converged: bool | None, optimal_energy: float,
                      num_operators: int | None = None,
                      energy_unit: str = "eV",
                      correlation_energy: float | None = None,
                      num_parameters: int | None = None,
                      final_max_gradient: float | None = None,
                      expressivity: float | None = None,
                      num_evaluations: int | None = None,
                      optimizer_steps: int | None = None,
                      metrics: Any = None, optimizer: str | None = None,
                      extra: dict | None = None,
                      energy_error: float | None = None,
                      energy_error_reason: str | None = None) -> None:
        """Write this step's ``[VARIATIONAL QUANTUM SUMMARY]``."""
        del optimizer
        cnot = None if metrics is None else getattr(metrics, "cnot_count", None)
        depth = None if metrics is None else getattr(metrics, "depth", None)
        g1 = None if metrics is None else getattr(metrics, "num_1q_gates", None)
        total = None if metrics is None else getattr(metrics, "total_gates", None)
        self._emit(*_R.summary(
            converged, float(optimal_energy), num_operators=num_operators,
            energy_unit=energy_unit, correlation_energy=correlation_energy,
            num_parameters=num_parameters,
            final_max_gradient=final_max_gradient,
            grad_threshold=self._thresholds.get("grad"),
            expressivity=expressivity, num_evaluations=num_evaluations,
            optimizer_steps=optimizer_steps, cnot_count=cnot,
            circuit_depth=depth, one_qubit_gates=g1, total_gates=total,
            extra=extra, energy_error=energy_error,
            energy_error_reason=energy_error_reason,
        ))

    def write_block(self, section: str, fields: dict,
                    framed: bool = False) -> None:
        """Write a flat ``[SECTION]`` of ``KEY: value`` lines."""
        self._emit(*_R.block(section, fields, framed))

    def start_scf_iterations(self, energy_unit: str, *, spin: bool = False,
                             energy_name: str = "electronic_energy",
                             timed: bool = True) -> None:
        """Open a self-consistency table before writing live iteration rows."""
        self._scf_spin = spin
        self._scf_timed = timed
        lines, widths = _R.scf_heading(energy_unit, spin, energy_name, timed)
        self._scf_widths = widths
        self._emit(*lines)

    def write_scf_iteration(self, row) -> None:
        """Write and flush one completed self-consistency iteration."""
        self._emit(*_R.scf_row(
            self._scf_widths, int(row["iter"]),
            row["clock_time"] if self._scf_timed else None,
            float(row["energy"]),
            None if row["dE"] is None else float(row["dE"]),
            float(row["residual"]),
            float(row.get("moment", 0.0)) if self._scf_spin else None,
        ))

    def finish_scf_iterations(self) -> None:
        """Separate the live iteration table from the next block."""
        self._emit("")

    def write_scf_iterations(self, rows, energy_unit: str, *,
                             energy_name: str = "electronic_energy",
                             clock_times: Sequence[str] = ()) -> None:
        """Write saved SCF records using the same renderer as live rows."""
        rows = [dict(row) for row in rows]
        if clock_times and len(clock_times) == len(rows):
            for row, clock in zip(rows, clock_times):
                row.setdefault("clock_time", clock)
        if rows:
            self.start_scf_iterations(
                energy_unit,
                spin=any("moment" in row for row in rows),
                energy_name=energy_name,
                timed=all("clock_time" in row for row in rows),
            )
            for row in rows:
                self.write_scf_iteration(row)
            self.finish_scf_iterations()

    def close(self) -> None:
        """Close the files this logger opened; standard output is left alone."""
        for fh, owned in self._sinks:
            if owned and not fh.closed:
                fh.close()

    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def append_optimization_summary(path: str, history, symbols=None,
                                positions=None, cell=None, units: str = "Angstrom",
                                energy_unit: str = "eV", fmax: float | None = None,
                                converged: bool | None = None,
                                status: str | None = None,
                                extra: dict | None = None) -> None:
    """Close the log with ``[GEOMETRY OPTIMIZATION SUMMARY]`` and ``[RELAXATION COMPLETE]``."""
    history = [dict(entry) for entry in history]
    if not history:
        return
    syms = None if symbols is None else [str(s) for s in symbols]
    lines = _R.optimization_summary(
        history, symbols=syms, positions=positions, cell=cell, units=units,
        energy_unit=energy_unit, fmax=fmax, converged=converged,
        status=status, extra=extra,
    )
    _write_lines(path, lines)


def append_quantum_echoes(
    path: str, results: Sequence[QuantumEchoesResult], *, order: int,
    steps: int, kick_steps: int = 1, max_perturbation: float = 0.1,
    field: Sequence[float] | None = None, spectrum: EchoSpectrum | None = None,
    spectrum_steps_per_sample: int | None = None,
    spectrum_path: str | os.PathLike[str] | None = None,
    field_direction: Sequence[float] | None = None,
    orbital_reference: MeanField | None = None,
) -> None:
    """Append a ``[QUANTUM ECHOES]`` block in the standard report format."""
    spectrum_info = None
    if spectrum is not None:
        destination = (
            Path(spectrum_path) if spectrum_path is not None else
            Path("spectrum.csv") if _is_stdout(path) else
            Path(path).with_name("spectrum.csv")
        )
        if not _is_stdout(path) and destination.resolve() == Path(path).resolve():
            raise ValueError("spectrum_path must differ from the main report path")
        spectrum.to_csv(destination)
        intensity = spectrum.intensities
        peaks = [
            (float(spectrum.energies[i]), float(intensity[i]),
             float(spectrum.amplitudes[i].real), float(spectrum.amplitudes[i].imag))
            for i in spectrum.peaks()
        ]
        spectrum_info = (
            str(destination), str(spectrum.window), int(spectrum.times.size),
            float(spectrum.time_step), float(spectrum.times[-1]),
            float(spectrum.resolution), float(spectrum.nyquist_energy),
            float(spectrum.elastic), spectrum_steps_per_sample, peaks,
        )
    orb_ref = (
        None if orbital_reference is None else
        (float(orbital_reference.homo_energy),
         float(orbital_reference.lumo_energy),
         float(orbital_reference.homo_lumo_gap))
    )
    samples = [
        (float(r.time), float(r.tau_p), float(r.perturbation_bound),
         float(r.fidelity), float(r.amplitude.real), float(r.amplitude.imag),
         float(r.response), float(r.correlation.real), float(r.correlation.imag))
        for r in results
    ]
    lines = _R.quantum_echoes(
        int(order), int(steps), int(kick_steps), float(max_perturbation),
        None if field is None else [float(v) for v in field],
        None if field_direction is None else [float(v) for v in field_direction],
        orb_ref, samples, spectrum_info,
    )
    _write_lines(path, lines)


def append_nested_otoc(
    path: str, results: Sequence[NestedOTOCResult], *, trotter_order: int,
    steps: int, butterfly: str, measurement: str,
    spectrum: OTOCSpectrum | None = None,
    spectrum_steps_per_sample: int | None = None,
    spectrum_path: str | os.PathLike[str] | None = None,
) -> None:
    """Append a ``[NESTED OTOC]`` report with compact samples and optional FFT CSV."""
    spectrum_info = None
    if spectrum is not None:
        destination = (
            Path(spectrum_path) if spectrum_path is not None else
            Path("otoc_spectrum.csv") if _is_stdout(path) else
            Path(path).with_name("otoc_spectrum.csv")
        )
        if not _is_stdout(path) and destination.resolve() == Path(path).resolve():
            raise ValueError("spectrum_path must differ from the main report path")
        spectrum.to_csv(destination)
        spectrum_info = (
            str(destination), int(spectrum.otoc_order), int(spectrum.times.size),
            float(spectrum.time_step), str(spectrum.window),
            float(spectrum.resolution), float(spectrum.nyquist_frequency),
            spectrum_steps_per_sample,
        )
    samples = [
        (float(r.time), int(r.otoc_order), float(r.correlator.real),
         float(r.correlator.imag), float(r.measurement_expectation))
        for r in results
    ]
    lines = _R.nested_otoc(
        int(trotter_order), int(steps), str(butterfly), str(measurement),
        samples, spectrum_info,
    )
    _write_lines(path, lines)


def append_performance(path: str, stages=None, wall_time_s=None,
                       resources=None, step: int | None = None,
                       extra: dict | None = None, native_stages=None) -> None:
    """Append a ``[PERFORMANCE]`` block to an existing ``output.txt``.

    ``native_stages`` are the exclusive seconds of the phases the native engine timed inside
    ``stages``: a breakdown of them, not an addition to their sum."""
    if step is None:
        step = log_steps(path) or None
    lines = _R.performance(
        stages=stages,
        wall_time_s=None if wall_time_s is None else float(wall_time_s),
        resources=resources, step=step, extra=extra, native_stages=native_stages,
    )
    _write_lines(path, lines)


def append_forces(path: str, symbols: Sequence[str], forces,
                  hellmann_feynman=None, pulay=None,
                  units: str = "eV/Angstrom", extra: dict | None = None,
                  unprojected=None, step: int | None = None,
                  convention: str | None = None) -> None:
    """Append a ``[FORCES]`` block to an existing ``output.txt``."""
    if step is None:
        step = log_steps(path) or None
    lines = _R.forces(
        [str(s) for s in symbols], forces,
        hellmann_feynman=hellmann_feynman, pulay=pulay, units=units,
        extra=extra, unprojected=unprojected, step=step, convention=convention,
    )
    _write_lines(path, lines)


def append_excitations(path: str, view, *, tolerance: float) -> None:
    """Append an ``[EXCITED STATES]`` block (one ``get_excitations`` request) to ``path``."""
    roots = []
    for root in range(view.num_states):
        transitions = ",".join(
            f"{t.occupied}{'' if t.spin is None else t.spin[0]}->{t.empty}"
            f"{'' if t.spin is None else t.spin[0]}({t.weight:.3f})"
            for t in view.transitions(root)
        )
        roots.append((
            float(view.energies[root]),
            float(view.wavelengths[root]),
            float(view.oscillator_strengths[root]),
            float(view.velocity_oscillator_strengths[root]),
            float(view.residuals[root]),
            None if view.spin_squared is None else float(view.spin_squared[root]),
            None if view.one_center_hartree is None else float(view.one_center_hartree[root]),
            None if view.one_center_xc is None else float(view.one_center_xc[root]),
            transitions,
        ))
    lines = _R.excitations(
        view.energy_unit, view.approximation, view.spin, view.kernel, view.functional,
        int(view.requested), int(view.added), float(tolerance), int(view.iterations),
        int(view.applications), view.work, view.irreps, view.irrep_blocking,
        None if view.reference_spin_squared is None else float(view.reference_spin_squared),
        view.spin_squared is not None,
        view.one_center_hartree is not None,
        view.one_center_xc is not None,
        roots,
    )
    _write_lines(path, lines)


def append_real_time(path: str, view, *, seconds: float) -> None:
    """Append a ``[REAL TIME]`` block (one ``get_real_time`` request) to ``path``."""
    periodic = None
    if view.periodic:
        periodic = (
            str(view.kernel), [int(n) for n in view.mesh], int(view.kpoints),
            float(view.electrons), [float(v) for v in view.diamagnetic],
            [float(v) for v in view.deficit], str(view.diamagnetic_source),
            view.momentum_residual, str(view.symmetry),
        )
    lines = _R.real_time(
        view.energy_unit, view.time_unit, view.length_unit, view.functional,
        view.propagator, float(view.time_step), int(view.steps),
        float(view.times[-1]), view.corrector_tolerance,
        view.effective_corrector_tolerance, view.corrector_iterations,
        int(view.builds), str(view.kick), str(view.gauge),
        [float(v) for v in view.direction], float(view.strength),
        view.width, view.step_width, view.step_width_bound,  # None: not computed by the route
        view.aliased_weight, view.kick_energy, view.energy_drift,
        str(view.max_energy_drift) if "max_energy_drift" in view._data else None,
        float(view.worst_norm_error), periodic, float(seconds), view.warning,
    )
    _write_lines(path, lines)


def append_record(path: str, title: str, view) -> None:
    """Append the block ``title`` of a view whose native ``record`` holds its lines."""
    fields = dict(view.record)
    _write_lines(path, _R.append_block(title, fields))


def append_block(path: str, title: str, fields: dict) -> None:
    """Append a flat key-value section ``title`` to ``path``."""
    _write_lines(path, _R.append_block(title, fields))


def parse_output(path: str) -> dict:
    """Reference parser for an ``output.txt`` run log."""
    return _native.run_log_parse(os.fspath(path))
