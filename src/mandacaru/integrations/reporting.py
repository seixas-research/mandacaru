"""Render native scientific results using Mandacaru's structured text protocol.

The keyed lines of the blocks are written in Rust (``mandacaru_engine::run_log``): each
``_native.run_log_*`` call reads the native result, integrals or problem it is given and the
options the calculator validated, and returns the block's lines in order.
"""

from types import SimpleNamespace
from .. import _native
from ..utils.logging import Logger, STDOUT
from . import nao_crystal, plane_waves
from .basis_report import basis_report


def write_forces(driver, result, geometry, *, internal, translated):
    import numpy as np
    from ase.data import chemical_symbols
    from ..utils.logging import append_forces
    from .history import DiskOptimizationHistory

    forces = driver.results["forces"]
    history = getattr(driver, "_optimization_history", None)
    if history is None or not isinstance(history, DiskOptimizationHistory):
        res = getattr(driver, "resources", None)
        history = DiskOptimizationHistory(scratch_dir=None if (res is None or getattr(res, "closed", True)) else str(res.scratch))
        driver._optimization_history = history
    summary = _native.force_summary(np.ascontiguousarray(forces, dtype=float))
    entry = dict(energy=float(driver.results["energy"]),
                 max_force=summary["max"], net_force=summary["net"])
    if history and geometry.same_as(driver._last_force_geometry):
        history.replace_last(entry)
    else:
        history.append(entry)
    driver._last_force_geometry = geometry
    driver._summary_written = False
    details = getattr(result, "force_details", {})
    extra = {key: value for key, value in details.items() if key not in ("gradient", "polish") and not isinstance(value, np.ndarray)}
    if (stress := driver.results.get("stress")) is not None:
        extra.update(_native.stress_log_fields([float(v) for v in stress]))
    for target in _targets(driver):
        append_forces(
            target, [chemical_symbols[z] for z in geometry.numbers],
            driver.results["forces"], extra=extra,
        )


def _append(driver, writer, *arguments, **options):
    """Append one block, written by the function ``writer`` of ``utils.logging``, to every target of the
    run log (``driver.txt``, and standard output when tracing)."""
    from ..utils import logging

    for target in _targets(driver):
        getattr(logging, writer)(target, *arguments, **options)


def write_excitations(driver, view, *, tolerance):
    """Append the ``[EXCITED STATES]`` block of one ``get_excitations`` request to the run log."""
    _append(driver, "append_excitations", view, tolerance=tolerance)


def write_real_time(driver, view, *, seconds):
    """Append the ``[REAL TIME]`` block of one ``get_real_time`` request to the run log."""
    _append(driver, "append_real_time", view, seconds=seconds)


def write_record(driver, title, view):
    """Append the block ``title`` of a view with a native ``record`` (``[DIELECTRIC FUNCTION]``,
    a crystal's ``[EXCITED STATES]``) to the run log."""
    _append(driver, "append_record", title, view)


def write_hubbard_response(driver, resp):
    """Append ``[HUBBARD RESPONSE]`` for a linear-response ``U`` measurement to the run log.

    A ``NAO`` crystal returns one row per element's shell (a list), every other route a
    native ``HubbardResponse``.
    """
    if isinstance(resp, list):
        fields = {
            f"{row['symbol']} l={row['l']}": f"U = {row['u']:.6f} {row['unit']}, chi0 = {row['chi0']:.6f}, chi = {row['chi']:.6f} (1/Ha), shells = {row['shells']}, analytic = {row['analytic']}"
            for row in resp
        }
    else:
        fields = _native.run_log_hubbard_response(resp)
    write_property_block(driver, "[HUBBARD RESPONSE]", fields)


def write_stress(driver, stress):
    """Append ``[STRESS]`` when stress was requested without forces."""
    fields = dict(_native.stress_log_fields([float(v) for v in stress]))
    write_property_block(driver, "[STRESS]", fields)


def write_property_block(driver, header, fields):
    """Append a structured key-value property block to every active run-log target."""
    from ..utils.logging import append_block

    for target in _targets(driver):
        append_block(target, header, fields)


def write_system(log, geometry):
    """Write the canonical ``[SYSTEM]`` block of ``geometry`` to ``log``."""
    from ase.data import chemical_symbols

    log.write_system(
        symbols=[chemical_symbols[z] for z in geometry.numbers], positions=geometry.positions, units=geometry.units,
        cell=geometry.cell, pbc=geometry.pbc, magmoms=(geometry.magnetic_moments if geometry.moment_vectors is None else geometry.moment_vectors),
    )


def write_solvation(log, result):
    """Write the implicit-solvent block of ``result``, when it has one."""
    if result.solvation is not None:
        log._emit("")
        log._emit(result.solvation.txt.rstrip())


def write_optimization_summary(driver, atoms=None, fmax=None, optimizer=None, force=False, status=None):
    from ase.data import chemical_symbols
    from ..structure import geometry_value
    from ..utils.logging import append_optimization_summary

    targets = _targets(driver)
    history = getattr(driver, "_optimization_history", [])
    if not targets or getattr(driver, "_summary_written", False) or not history or (len(history) < 2 and not force):
        return False
    converged = None
    if optimizer is not None:
        if fmax is None:
            fmax = optimizer.fmax
        converged = bool(optimizer.converged())
    geometry = driver._last_force_geometry if atoms is None else geometry_value(atoms)
    for target in targets:
        append_optimization_summary(
            target, history, symbols=[chemical_symbols[z] for z in geometry.numbers],
            positions=geometry.positions, cell=geometry.cell, units=geometry.units, energy_unit="eV",
            fmax=fmax, converged=converged, status=status,
        )
    driver._summary_written = True
    return True


#: State-vector pairs sampled per row of the ``expr`` column (twice as many preparations).
EXPRESSIVITY_PAIRS = 400


def _targets(driver):
    raw = ([str(driver.txt)] if driver.txt is not None else []) + ([STDOUT] if driver.trace else [])
    return list(dict.fromkeys(raw))


def write_performance(driver, result, wall_time_s, *, solver_ran):
    """Append the ``[PERFORMANCE]`` block of one ``calculate`` call.

    The block closes the step, after the forces: the nuclear gradient is
    usually the largest stage of a relaxation step. The stages are the clocks
    around the native calls (``Mandacaru._stage``); the solver's own time is
    the one the native result reports, and is left out when the solver did not
    run (forces requested on a result that already existed).
    """
    from ..backends.providers import qpu_usage
    from ..utils.logging import append_performance
    from ..resources import layout_label
    from ..utils.profiling import Timings

    targets = _targets(driver)
    if not targets:
        return
    # The block owns the processor layout and the context's high-water marks over its life (the
    # reservation peak, the most worker threads at once), beside the process peak.
    resources = Timings(parallelization=layout_label(driver.context)).resources() | driver.context.peaks()
    extra = {}
    if solver_ran and result._problem is not None:
        extra["solver_wall_time_s"] = result.timings["solve_seconds"]
    if driver.provider is not None and driver._shots:
        extra.update(qpu_usage(driver.provider, cumulative=True))
    # The native stages are the phases the engine timed since this call began: a breakdown of
    # its time, not an addition to the stages (which hold them).
    for target in targets:
        append_performance(target, stages=dict(driver._stages), wall_time_s=wall_time_s, resources=resources,
                           extra=extra or None, native_stages=dict(driver.context.stage_seconds(since=driver._native_marks)))


def _write_scf(log, driver, result, *, skip_iterations=False, scf_clock_times=()):
    """``[SCF SETUP]`` and ``[SCF ITERATIONS]`` from the native SCF's saved history."""
    snapshot = driver.native_reference.snapshot() if result._problem is not None else result._raw
    guess = "sap" if ((driver._basis_spec or {}).get("name") == "NAO" and driver._precision == "float64") else "hcore"
    setup = dict(_native.run_log_scf_setup(snapshot, driver._scf_options, guess)) | {"compute_device": driver.context.compute_device()} | getattr(driver.native_reference, "raised_thresholds", {})
    log.write_block("SCF SETUP", setup)
    if not skip_iterations:
        log.write_scf_iterations(_native.run_log_scf_rows(snapshot, result.energy_unit), result.energy_unit, clock_times=scf_clock_times)


def _write_active_space(log, driver, result):
    model = result.hamiltonian
    # The block owns the warning that the selection splits a degenerate orbital group where no
    # deterministic frame fixes it (a crystal's supercell): the energy then depends on the
    # eigensolver's choice inside the group, and a force is refused (`MeanField::split_groups`).
    log.write_tabled("ACTIVE SPACE", *_native.run_log_active_space(model, result._reference.split_groups(model), driver._active_spec.get("method", "energy"), driver.integrals.n_orbitals))


def _expressivity(driver, result, count):
    """The expressivity of the ansatz after ``count`` parameters, from native samples."""
    from ..analysis.expressibility import calculate_kl_divergence

    # The Haar dimension is the sector the problem's states live in (the number sector, or its
    # symmetry restriction or tapered image), which the problem owns.
    problem = result._problem
    fidelities = problem.sample_fidelities(
        result._raw["indices"][:count], pairs=EXPRESSIVITY_PAIRS, seed=0, product_form=True
    )
    return calculate_kl_divergence(fidelities, driver.n_qubits, num_bins=75, dimension=problem.haar_dimension)


def _write_variational(log, driver, result, log_expressivity, *, live_emitted=frozenset(), preface_written=False):
    searching = driver._search is not None
    if not (preface_written and not searching):
        if driver._energy_measurement is not None:
            log.write_block("ENERGY MEASUREMENT", driver._energy_measurement, framed=True)
        if driver._gradient_measurement is not None:
            log.write_block("GRADIENT MEASUREMENT", driver._gradient_measurement, framed=True)
        # The thresholds belong to the growth loop of the ADAPT methods; a search has no growth
        # budget, its `max_steps` is one of the search lines of `extra`.
        lineage, start_energy = _native.run_log_lineage(driver._resume_lineage, str(driver._resume_path), result._raw if searching else None, result._problem, result.energy_unit)
        grows = driver.method.endswith("adapt-vqe") and not searching
        log.write_optimizer_setup(
            driver._optimizer["method"], result.reference_energy, result.energy_unit,
            convergence=driver._convergence if grows else None,
            max_iterations=driver._max_growth if grows else None, start_energy=start_energy,
            extra={**_native.run_log_optimizer_setup(
                driver.problem, result._raw, result.energy_unit, driver._pool, driver._optimizer, driver._search,
                method=driver.method, precision=driver._precision, execute_circuits=driver._execute_circuits, shots=driver._shots,
                record=getattr(driver, "_search_record", None), sparse=driver._sparse, sector=driver._sector, device=driver._device,
                transfer=(driver._transfer_threshold, driver._transfer_steps) if driver._transfer else None,
                growth=(driver._quenching, driver._tetris, driver._prune), provider=getattr(driver.provider, "name", None)),
                "compute_device": driver.context.compute_device()},
            gradient_method="analytic", gradient_units="Ha/rad", lineage=lineage,
        )
    elif getattr(driver, "_log_thresholds", None):
        log._thresholds = dict(driver._log_thresholds)
    if driver.capabilities.solver == "vqe":  # a fixed ansatz: no growth, and an [ANSATZ] block
        log.write_block("ANSATZ", _native.run_log_ansatz(result._problem, result.solver, pool=driver._pool, include_singles=bool(driver._include_singles),
                                                         product_form=bool(driver._trotter), hva=driver._hva, profile=driver._profile))
    if "ITERATIONS" not in live_emitted or bool(log_expressivity):
        for i, row in enumerate(result.iterations, 1):
            log.write_iteration(
                i,
                [SimpleNamespace(label=row.operator_label)],
                [row.max_gradient],
                0,
                _expressivity(driver, result, row.num_parameters) if log_expressivity else None,
                row.energy,
                row.num_parameters,
                energy_unit=result.energy_unit,
                metrics=row.metrics,
                optimizer_steps=row.optimizer_steps,
                energy_error=row.energy_error,
                pool_index=row.pool_index,
            )
    if "MARKOV CHAIN" not in live_emitted:
        for row in result.steps:
            log.write_chain_step(
                step=row.step, length=len(row.proposed), energy=row.energy, delta_energy=row.delta_energy,
                current_energy=row.current_energy, log_acceptance=row.log_acceptance, accepted=row.accepted,
                energy_unit=result.energy_unit, action=f"{row.move}@{row.position}")
    log.write_summary(
        result.success, result.optimal_energy, num_operators=result.num_operators,
        energy_unit=result.energy_unit, energy_error=result.energy_error,
        energy_error_reason=result.energy_error_reason, correlation_energy=result.correlation_energy,
        num_parameters=result.num_parameters, final_max_gradient=result.final_max_gradient,
        num_evaluations=result.num_evaluations, optimizer_steps=result.optimizer_steps,
        optimizer=driver._optimizer["method"],
        extra={**(_native.run_log_search_summary(result._raw, result.final_energy, result.energy_unit)
                  if searching else {}),
               "termination": result.timings["termination"],
               **_native.run_log_verification(result._raw),
               **({"pruned_operators": len(result.pruned_operators)} if driver._prune else {})},
    )


def write_step_header(driver, geometry):
    """Open the step once in the unified live log: banner (fresh file) and canonical ``[SYSTEM]``."""
    targets = _targets(driver)
    if not targets:
        return
    with Logger(targets, n_qubits=None) as log:
        if geometry is not None:
            write_system(log, geometry)


def _write_unframed(log, driver):
    """``[DEGENERATE FRAME]``: the levels of a crystal's model whose orbitals keep the eigensolver's frame."""
    for energy, degeneracy in getattr(driver._supplied_model, "unframed_levels", ()):
        log.write_block("DEGENERATE FRAME", {"level_Ha": f"{energy:.8f}", "degeneracy": degeneracy, "frame": "eigensolver (no operator resolves the level; a truncated ansatz on it is not unique)"})


def write_quantum_preface(driver, reference, geometry):
    """Write canonical pre-optimization blocks for a quantum run right before the live quantum
    solver starts, so ``[BASIS]``, ``[ELECTRONS]``, ``[SCF SETUP]``, ``[SCF ITERATIONS]`` and
    ``[OPTIMIZATION SETUP]`` precede live ``[ITERATIONS]`` / ``[MARKOV CHAIN]`` in reading order."""
    targets = _targets(driver)
    if not targets:
        return
    unit = "Ha" if driver._atomic_units else "eV"
    model = None if reference is None else reference.hamiltonian
    with Logger(targets, n_qubits=driver.n_qubits, append=True, banner=False, advance_step=False) as log:
        log.write_basis(*basis_report(driver, geometry))
        log.write_electrons(_native.run_log_electrons(
            driver.problem, {}, None,
            driver.integrals if geometry is not None else None, model=model, unit=unit,
            grid_spacing=driver._grid_spacing, kinetic=driver._kinetic, loaded_two_body=driver._loaded_two_body,
            two_body=(driver._two_body_representation, driver._two_body_truncation_ev) if driver._two_body_requested
            else None, kpts=driver._kpts_spec["size"], charge=driver._charge, taper=driver._taper, mapping=driver._mapping))
        if geometry is not None:
            log.write_block("SYMMETRY", _native.symmetry_log_fields(
                geometry.native(), {}, driver.problem, None, method=driver.method,
                moments=geometry.magnetic_moments, moment_vectors=geometry.moment_vectors,
                unrestricted=bool(driver._unrestricted),
                spin_orbit=bool(driver._has_spin_orbit_dataset(geometry)), context=driver.context))
        if geometry is not None and driver.native_reference is not None:
            snapshot = driver.native_reference.snapshot()
            log.write_block("SCF SETUP", {**_native.run_log_scf_setup(snapshot, driver._scf_options, "sap" if ((driver._basis_spec or {}).get("name") == "NAO" and driver._precision == "float64") else "hcore"), "compute_device": driver.context.compute_device(), **getattr(driver.native_reference, "raised_thresholds", {})})
            log.write_scf_iterations(_native.run_log_scf_rows(snapshot, unit), unit)
        _write_unframed(log, driver)
        if driver._active_spec is not None and reference is not None:
            log.write_tabled("ACTIVE SPACE", *_native.run_log_active_space(
                model, reference.scf.split_groups(model), driver._active_spec.get("method", "energy"), driver.integrals.n_orbitals))
        if driver._embedded is not None:
            log.write_tabled("EMBEDDING", *_native.run_log_embedding(driver._embedded, unit))
        if driver._search is None:
            if driver._energy_measurement is not None:
                log.write_block("ENERGY MEASUREMENT", driver._energy_measurement, framed=True)
            if driver._gradient_measurement is not None:
                log.write_block("GRADIENT MEASUREMENT", driver._gradient_measurement, framed=True)
            if driver._shots:
                ref_e = None if reference is None else float(reference.optimal_energy)
            else:
                ref_ha = float(driver.problem.evaluate([], indices=[])["energy_ha"])
                ref_e = float(_native.to_user_units(ref_ha, "energy", atomic_units=driver._atomic_units))
            if ref_e is not None:
                lineage, start_energy = _native.run_log_lineage(driver._resume_lineage, str(driver._resume_path), None, driver.problem, unit)
                grows = driver.method.endswith("adapt-vqe")
                log.write_optimizer_setup(
                    driver._optimizer["method"], ref_e, unit,
                    convergence=driver._convergence if grows else None,
                    max_iterations=driver._max_growth if grows else None, start_energy=start_energy,
                    extra={**_native.run_log_optimizer_setup(
                        driver.problem, {}, unit, driver._pool, driver._optimizer, None,
                        method=driver.method, precision=driver._precision, execute_circuits=driver._execute_circuits, shots=driver._shots,
                        record=getattr(driver, "_search_record", None), sparse=driver._sparse, sector=driver._sector, device=driver._device,
                        transfer=(driver._transfer_threshold, driver._transfer_steps) if driver._transfer else None,
                        growth=(driver._quenching, driver._tetris, driver._prune), provider=getattr(driver.provider, "name", None)),
                        "compute_device": driver.context.compute_device()},
                    gradient_method="analytic", gradient_units="Ha/rad", lineage=lineage,
                )
                driver._log_thresholds = dict(log._thresholds)
                return True
            return False
        return True


def write_calculation(driver, result, geometry, *, log_expressivity=False, live_emitted=frozenset(), header_written=False, scf_clock_times=(), preface_written=False):
    targets = _targets(driver)
    if not targets:
        return
    is_pw, is_nao_crys, quantum, crystal = driver._plane_waves is not None, isinstance(result, nao_crystal.NaoCrystalResult), result._problem is not None, getattr(result, "_crystal", None)
    with Logger(targets, n_qubits=driver.n_qubits if quantum else None, append=True if header_written else None, banner=not header_written, advance_step=not header_written) as log:
        if not header_written and geometry is not None: write_system(log, geometry)
        if not preface_written:
            if "BASIS" not in live_emitted:
                log.write_basis(dict(result._raw["basis_meta"])) if is_nao_crys else log.write_basis(*(plane_waves.basis_report(driver, geometry, result) if is_pw else basis_report(driver, geometry)))
            if not is_pw and not is_nao_crys:
                log.write_electrons(_native.run_log_electrons(
                    result._problem, result._raw, result.periodic if crystal is not None else None, driver.integrals if geometry is not None else None,
                    model=result._model, unit=result.energy_unit, grid_spacing=driver._grid_spacing, kinetic=driver._kinetic, loaded_two_body=driver._loaded_two_body,
                    two_body=(driver._two_body_representation, driver._two_body_truncation_ev) if driver._two_body_requested else None,
                    kpts=driver._kpts_spec["size"], charge=driver._charge, taper=driver._taper, mapping=driver._mapping))
                if geometry is not None:
                    log.write_block("SYMMETRY", _native.symmetry_log_fields(
                        geometry.native(), result._raw, result._problem, crystal, method=result.method, moments=geometry.magnetic_moments, moment_vectors=geometry.moment_vectors,
                        unrestricted=bool(driver._unrestricted), spin_orbit=bool(result._raw.get("spinor") or driver._has_spin_orbit_dataset(geometry)), context=driver.context))
            if is_pw or is_nao_crys:
                src = result._raw["plane_wave_basis"] if is_pw else result._raw
                if "SCF SETUP" not in live_emitted: log.write_block("SCF SETUP", dict(src["scf_setup"]))
                if "SCF ITERATIONS" not in live_emitted and src.get("scf_iterations"):
                    log.write_scf_iterations(src["scf_iterations"], result.energy_unit, energy_name="free_energy", clock_times=scf_clock_times)
            elif geometry is not None and driver.native_reference is not None:
                _write_scf(log, driver, result, skip_iterations="SCF ITERATIONS" in live_emitted, scf_clock_times=scf_clock_times)
            elif crystal is not None:
                if "SCF SETUP" not in live_emitted: log.write_block("SCF SETUP", _native.run_log_crystal_scf_setup(result.periodic))
                if "SCF ITERATIONS" not in live_emitted:
                    log.write_scf_iterations(_native.run_log_crystal_scf_rows(result.periodic, result.energy_unit), result.energy_unit, energy_name="free_energy", clock_times=scf_clock_times)
            _write_unframed(log, driver)
            if driver._active_spec is not None and result._reference is not None: _write_active_space(log, driver, result)
            if quantum and driver._embedded is not None: log.write_tabled("EMBEDDING", *_native.run_log_embedding(driver._embedded, result.energy_unit))
        if quantum:
            _write_variational(log, driver, result, log_expressivity, live_emitted=live_emitted, preface_written=preface_written)
        else:
            u = result.energy_unit
            if is_pw:
                summary = {"converged": result.success, "iterations": result._raw["plane_wave_basis"]["iterations"], f"energy_{u}": result.optimal_energy}
            elif is_nao_crys:
                summary = {"converged": result.success, "iterations": result._raw["n_iterations"], f"energy_{u}": result.optimal_energy, **({"multigrid_scf": result._raw["multigrid_scf"]} if result._raw.get("multigrid_scf") else {}), **_native.run_log_hubbard(result._raw, u), **_native.run_log_dispersion(result.dispersion, u)}
            else:
                dh = result.double_hybrid
                dh_fields = {} if dh is None else {f"{k}_{u}" if k != "mp2_scale" else k: dh[k] for k in ("hybrid_scf_energy", "mp2_correlation", "mp2_os_correlation", "mp2_ss_correlation", "mp2_scale", "mp2_scaled_energy")}
                summary = {"converged": result.success, "occupation": getattr(driver.native_reference, "occupation", None), **dh_fields, f"energy_{u}": result.optimal_energy, **result._raw.get("excited_state", {}), **_native.run_log_exact_exchange(driver.native_reference, u), **_native.run_log_hubbard(result._raw, u), **_native.run_log_sic(driver.native_reference, u), **_native.run_log_dispersion(result.dispersion, u)}
            log.write_block("SCF SUMMARY", summary, framed=True)
            write_solvation(log, result)
            ef_opts = getattr(driver, "_electric_field_options", None) or {}
            ef_info = getattr(result.periodic, "electric_field_info", None) if crystal is not None else None
            if ef_opts or ef_info is not None:
                ef_vec = ef_opts.get("electric_field", [0.0, 0.0, 0.0])
                ef_fields = {"field_V_per_A": f"[{ef_vec[0]:.4f}, {ef_vec[1]:.4f}, {ef_vec[2]:.4f}]", "dipole_correction": bool(ef_opts.get("dipole_correction", False))}
                if ef_info is not None:
                    dip = ef_info["dipole"]
                    ef_fields.update({"dipole_e_bohr": f"[{dip[0]:.6f}, {dip[1]:.6f}, {dip[2]:.6f}]", "e_ext_ha": f"{ef_info['e_ext']:.8f}", "e_dipole_ha": f"{ef_info['e_dipole']:.8f}"})
                log._emit("")
                log.write_block("EXTERNAL ELECTRIC FIELD", ef_fields)
            if (pc_map := driver.results.get("partial_charges")) and geometry is not None:
                from ase.data import chemical_symbols
                syms = [chemical_symbols[z] for z in geometry.numbers]
                pc_fields = {k: v for m_name, pc in pc_map.items() for k, v in [(f"{m_name}_net_charge_e", f"{pc['net_charge']:+.6f}"), *((f"{m_name}_{i}_{s}", f"q={pc['charges'][i]:+.6f}" + (f" m={pc['magnetic_moments'][i]:+.4f}" if pc.get("magnetic_moments") is not None else "")) for i, s in enumerate(syms))]}
                log._emit("")
                log.write_block("ATOMIC PARTIAL CHARGES", pc_fields)
