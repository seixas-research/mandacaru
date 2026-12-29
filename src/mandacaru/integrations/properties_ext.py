"""Calculator hand-offs for Born effective charges (NAO-AE & quantum), crystal elastic constants,
IR/Raman/NAC spectroscopy, real-space LDOS, and Tersoff-Hamann STM simulation.

All numerics live in Rust; this module validates options, retrieves converged states, and wraps
native results into dataclasses.
"""

from __future__ import annotations

import numpy as np

from .. import _native
from ..analysis.properties import (
    DfptPhononResult,
    ElasticConstantsResult,
    LdosResult,
    SpectroscopyResult,
    StmImage,
    SuperconductivityResult,
    VdosResult,
)
from ..units import to_bohr


def _ensure_run(calculation):
    if calculation.result is None:
        atoms = calculation._attached_atoms
        if atoms is None:
            raise RuntimeError("run a calculation before requesting derived properties")
        calculation.calculate(atoms, properties=("energy",))
    return calculation.result


def _nao_ae_request(result):
    req = getattr(result, "_request", None)
    if req is None:
        raise NotImplementedError("this property is implemented for periodic NAO-AE DFT crystals")
    return {k: v for k, v in _native.nao_ae_three_periodic(req, "this property").items() if k not in ("project_translation", "multigrid_scf")}


def born_effective_charges_extended(
    calculation,
    *,
    method="dipole_derivative",
    displacement=0.01,
    field_step=0.001,
    kpts=None,
    symmetry_reduce=True,
    acoustic_sum_rule="report",
):
    """Born effective charges for periodic NAO-AE, molecular mean-field, and variational quantum runs."""
    result = _ensure_run(calculation)
    impose = acoustic_sum_rule == "impose"

    # 1. Periodic NAO-AE DFT crystal (Berry phase)
    if getattr(result, "_request", None) is not None:
        req = _nao_ae_request(result)
        berry_mesh = None if kpts is None else [int(n) for n in kpts]
        return _native.nao_ae_crystal_born_charges(
            calculation.context,
            berry_mesh=berry_mesh,
            displacement=float(displacement),
            symmetry_reduce=bool(symmetry_reduce),
            impose_asr=impose,
            **req,
        )

    # 2. Variational quantum algorithms (VQE, ADAPT-VQE, VASQA, VALSQA)
    if calculation.capabilities.quantum:
        if calculation.capabilities.objective == "subspace":
            raise NotImplementedError("Born effective charges for subspace quantum methods are not built")
        mf = calculation.native_reference
        model = result.hamiltonian
        problem = result._problem
        if getattr(result, "_nao_ae_model", None) is not None or (mf is None and getattr(calculation, "_geometry", None) is not None and any(calculation._geometry.pbc)):
            raise NotImplementedError("Born effective charges for periodic quantum states are not built")
        if mf is None or model is None or problem is None or "state" not in result._raw:
            raise ValueError("quantum Born effective charges require a molecular statevector quantum calculation")
        state = np.ascontiguousarray(result._raw["state"])
        indices = [int(i) for i in result._raw.get("indices", ())]
        params = np.ascontiguousarray(result.optimal_parameters, dtype=float)
        return mf.quantum_born_charges(
            problem,
            model,
            state,
            indices,
            params,
            solver=calculation.method,
            method=method,
            mapping=calculation._mapping,
            pool=calculation._pool or "fermionic",
            trotter=bool(calculation._trotter),
            sector=bool(calculation._sector),
            symmetry_sector=bool(calculation._symmetry_sector),
            include_singles=bool(calculation._include_singles),
            sparse=bool(calculation._sparse),
            taper=bool(calculation._taper),
            whole_pool=calculation.capabilities.whole_pool,
            displacement=float(displacement),
            field_step=float(field_step),
            impose_asr=impose,
        )

    # 3. Molecular mean-field (NAO-AE / PAW-LCAO / GTO)
    mf = calculation.native_reference
    if mf is None:
        raise ValueError("Born effective charges require a converged mean-field or quantum state")
    return mf.born_charges(
        method=method,
        displacement=float(displacement),
        field_step=float(field_step),
        impose_asr=impose,
    )


def elastic_constants(
    calculation,
    *,
    method="stress_strain",
    convention="lagrangian",
    strains=(0.005,),
    use_symmetry=True,
    relax_ions=False,
    force_tolerance=1e-4,
    max_relax_steps=30,
):
    """Crystal elastic stiffness tensor C_ij (Voigt), VRH moduli, and Born stability for NAO-AE DFT."""
    result = _ensure_run(calculation)
    req = _nao_ae_request(result)
    raw = _native.nao_ae_crystal_elastic(
        calculation.context,
        method=method,
        convention=convention,
        strains=[float(s) for s in strains],
        use_symmetry=bool(use_symmetry),
        relax_ions=bool(relax_ions),
        force_tolerance=float(force_tolerance),
        max_relax_steps=int(max_relax_steps),
        **req,
    )
    out = ElasticConstantsResult.from_native(raw)
    from .reporting import write_property_block

    write_property_block(calculation, "[ELASTIC CONSTANTS]", {
        "method": out.method,
        "crystal_system": out.crystal_system,
        "bulk_modulus_hill_GPa": f"{out.moduli_gpa['bulk_hill']:.4f}",
        "shear_modulus_hill_GPa": f"{out.moduli_gpa['shear_hill']:.4f}",
        "youngs_modulus_hill_GPa": f"{out.moduli_gpa['young_hill']:.4f}",
        "poissons_ratio_hill": f"{out.moduli_gpa['poisson_hill']:.4f}",
        "born_stable": bool(out.stability["stable"]),
    })
    return out


def ir_raman_spectrum(
    calculation,
    *,
    displacement=0.01,
    field_step=0.002,
    compute_raman=True,
    nac=False,
    q_direction=(0.0, 0.0, 1.0),
    impose_asr=True,
    kpts=None,
    dielectric_kernel="independent",
    dielectric_tda=False,
    use_translational_invariance=True,
    masses_amu=None,
):
    """Vibrational modes, IR intensities, and Raman activities (with NAC for polar crystals)."""
    result = _ensure_run(calculation)
    masses = None if masses_amu is None else [float(m) for m in masses_amu]

    if getattr(result, "_request", None) is not None:
        req = _nao_ae_request(result)
        berry_mesh = None if kpts is None else [int(n) for n in kpts]
        raw = _native.nao_ae_crystal_ir_raman(
            calculation.context,
            displacement=float(displacement),
            berry_mesh=berry_mesh,
            dielectric_kernel=dielectric_kernel,
            dielectric_tda=bool(dielectric_tda),
            compute_raman=bool(compute_raman),
            nac=bool(nac),
            q_direction=[float(v) for v in q_direction],
            impose_asr=bool(impose_asr),
            use_translational_invariance=bool(use_translational_invariance),
            masses_amu=masses,
            **req,
        )
        out = SpectroscopyResult.from_native(
            raw,
            numbers=req["numbers"],
            positions_bohr=req["positions"],
            cell_bohr=req["cell"],
            periodic=True,
        )
        from .reporting import write_property_block

        write_property_block(calculation, "[IR / RAMAN SPECTRUM]", {
            "modes": len(out.modes["frequencies_cm1"]),
            "nac_applied": bool(out.modes.get("nac_applied", False)),
            "raman_computed": bool(compute_raman),
        })
        return out

    if calculation.capabilities.quantum:
        raise NotImplementedError("IR/Raman spectroscopy is implemented for mean-field DFT/HF states, not variational quantum states")
    mf = calculation.native_reference
    if mf is None:
        raise ValueError("IR/Raman spectroscopy requires a converged molecular or periodic NAO-AE state")
    raw = mf.ir_raman(
        displacement=float(displacement),
        field_step=float(field_step),
        compute_raman=bool(compute_raman),
        impose_asr=bool(impose_asr),
        masses_amu=masses,
    )
    atoms = calculation._attached_atoms
    if atoms is not None:
        return SpectroscopyResult.from_native(
            raw,
            numbers=[int(z) for z in atoms.numbers],
            positions_bohr=np.asarray(to_bohr(atoms.positions), dtype=float),
            cell_bohr=np.asarray(to_bohr(np.asarray(atoms.cell)), dtype=float),
            periodic=bool(any(atoms.pbc)),
        )
    return SpectroscopyResult.from_native(raw)


def ldos(
    calculation,
    e_min,
    e_max,
    *,
    shape=(24, 24, 24),
    fermi_referenced=True,
    smearing="step",
    smearing_width=0.05,
    units="eV", **sampling,
):
    """Energy-windowed 3D real-space LDOS for converged periodic NAO-AE or molecular states.

    A crystal is sampled on ``shape`` points of its cell. ``sampling`` is for a molecule: ``grid``, or a
    grid of ``grid_spacing`` Angstrom (default: that of the calculation's output, 0.2 Angstrom
    for ``NAO-AE``); give one of the two.
    """
    result = _ensure_run(calculation)
    e_min_ha = float(_native.energy_to_hartree(float(e_min), units))
    e_max_ha = float(_native.energy_to_hartree(float(e_max), units))
    width_ha = float(_native.energy_to_hartree(float(smearing_width), units))

    crystal_state = result._raw.get("crystal_state")
    if crystal_state is not None:
        fermi_ha = float(result._raw["fermi_hartree"])
        raw = crystal_state.ldos(
            fermi_ha,
            e_min_ha,
            e_max_ha,
            [int(n) for n in shape],
            fermi_referenced=bool(fermi_referenced),
            smearing=smearing,
            smearing_width_ha=width_ha, **sampling,
        )
        return LdosResult.from_native(raw, calculation.context)

    mf = calculation.native_reference
    if mf is None:
        raise ValueError("LDOS requires a converged periodic NAO-AE or molecular calculation")
    raw = mf.ldos(
        e_min_ha,
        e_max_ha,
        fermi_referenced=bool(fermi_referenced),
        smearing=smearing,
        smearing_width_ha=width_ha, grid=result._native_grid(**sampling),
    )
    return LdosResult.from_native(raw, calculation.context)


def stm(
    calculation,
    bias_v,
    *,
    grid_xy=(32, 32),
    mode="constant_height",
    z_ang=2.0,
    isovalue=1e-4,
    z_min_ang=0.5,
    z_max_ang=5.0,
    nz=16,
    relative_to_top_atom=True,
    smearing="fermi-dirac",
    smearing_width_ev=0.05,
    spin=None,
):
    """Tersoff-Hamann simulated STM image (constant-height or constant-current) for NAO-AE crystals."""
    result = _ensure_run(calculation)
    crystal_state = result._raw.get("crystal_state")
    if crystal_state is None:
        raise NotImplementedError("STM simulation requires a converged periodic NAO-AE calculation")
    fermi_ha = float(result._raw["fermi_hartree"])
    width_ha = float(_native.energy_to_hartree(float(smearing_width_ev), "eV"))
    raw = crystal_state.stm(
        fermi_ha,
        float(bias_v),
        [int(grid_xy[0]), int(grid_xy[1])],
        mode=mode,
        z_bohr=float(to_bohr(float(z_ang))),
        isovalue=float(isovalue),
        z_min_bohr=float(to_bohr(float(z_min_ang))),
        z_max_bohr=float(to_bohr(float(z_max_ang))),
        nz=int(nz),
        relative_to_top_atom=bool(relative_to_top_atom),
        smearing=smearing,
        smearing_width_ha=width_ha,
        spin=None if spin is None else int(spin),
    )
    out = StmImage.from_native(raw)
    from .reporting import write_property_block

    write_property_block(calculation, "[STM]", {
        "mode": out.mode,
        "bias_V": f"{out.bias_v:.4f}",
        "grid_xy": f"{out.shape[0]} x {out.shape[1]}",
    })
    return out


def phonon_dispersion(
    calculation,
    q_points=None,
    *,
    supercell=(3, 3, 1),
    supercell_kmesh=(1, 1, 1),
    displacement=0.02,
    impose_asr=True,
    masses_amu=None,
):
    """Finite-q supercell phonon dispersion for periodic NAO-AE DFT crystals."""
    result = _ensure_run(calculation)
    req = _nao_ae_request(result)
    q_list = [] if q_points is None else [[float(x) for x in q] for q in q_points]
    return _native.nao_ae_crystal_phonon_dispersion(
        calculation.context,
        supercell=[int(n) for n in supercell],
        supercell_kmesh=[int(n) for n in supercell_kmesh],
        displacement=float(displacement),
        impose_asr=bool(impose_asr),
        q_points=q_list,
        masses_amu=None if masses_amu is None else [float(m) for m in masses_amu],
        **req,
    )


def double_resonance_raman(
    calculation,
    *,
    laser_energies_ev=(2.33,),
    supercell=(3, 3, 1),
    supercell_kmesh=(1, 1, 1),
    displacement=0.02,
    coarse_kmesh=(6, 6, 1),
    dense_kmesh=(24, 24, 1),
    q_mesh=(12, 12, 1),
    electronic_broadening_ev=0.08,
    raman_fwhm_cm1=25.0,
    raman_range_cm1=(800.0, 3200.0),
    raman_points=600,
    temperature_k=300.0,
    pol_in=(1.0, 0.0, 0.0),
    pol_out=(1.0, 0.0, 0.0),
    include_first_order=True,
    include_two_phonon=True,
    defect_model="on_site",
    defect_strength_ev=1.36,
    defect_atom=0,
    defect_q_tf=0.5,
    band_window_ev=4.5,
    min_phonon_cm1=100.0,
    displacement_directions=None,
):
    """4th-order KHD Double-Resonance Raman spectroscopy (G, D, D', 2D/G' bands) for periodic
    NAO-AE DFT crystals (e.g. graphene).

    ``displacement_directions`` lists the Cartesian directions (0, 1, 2) of the phonon
    displacements (default: all three)."""
    req = _nao_ae_request(_ensure_run(calculation))
    lasers = [float(laser_energies_ev)] if isinstance(laser_energies_ev, (int, float)) else [float(e) for e in laser_energies_ev]
    out = _native.nao_ae_crystal_double_resonance_raman(
        calculation.context,
        supercell=[int(n) for n in supercell],
        supercell_kmesh=[int(n) for n in supercell_kmesh],
        displacement=float(displacement),
        coarse_kmesh=[int(n) for n in coarse_kmesh],
        dense_kmesh=[int(n) for n in dense_kmesh],
        q_mesh=[int(n) for n in q_mesh],
        laser_energies_ev=lasers,
        electronic_broadening_ev=float(electronic_broadening_ev),
        raman_fwhm_cm1=float(raman_fwhm_cm1),
        raman_min_cm1=float(raman_range_cm1[0]), raman_max_cm1=float(raman_range_cm1[1]),
        raman_points=int(raman_points),
        temperature_k=float(temperature_k),
        pol_in=[float(v) for v in pol_in],
        pol_out=[float(v) for v in pol_out],
        include_first_order=bool(include_first_order),
        include_two_phonon=bool(include_two_phonon),
        defect_model=str(defect_model),
        defect_strength_ev=float(defect_strength_ev),
        defect_atom=int(defect_atom),
        defect_q_tf=float(defect_q_tf),
        band_window_ev=float(band_window_ev),
        min_phonon_cm1=float(min_phonon_cm1),
        displacement_directions=displacement_directions,
        **req,
    )
    from .reporting import write_property_block

    write_property_block(calculation, "[DOUBLE-RESONANCE RAMAN]", {
        "supercell": "x".join(str(x) for x in out["supercell"]),
        "dense_kmesh": "x".join(str(x) for x in out["dense_kmesh"]),
        "q_mesh": "x".join(str(x) for x in out["q_mesh"]),
        "lasers_eV": ", ".join(f"{e:.3f}" for e in lasers),
    })
    return out


def dfpt_phonons(
    calculation,
    *,
    q_mesh=(2, 2, 2),
    q_path=None,
    dfpt_tolerance=1e-7,
    dfpt_max_iterations=80,
    impose_asr=True,
    masses_amu=None,
    compute_vdos=True,
    vdos_q_mesh=(8, 8, 8),
    vdos_method="gaussian",
    vdos_width_cm1=10.0,
    vdos_n_points=400,
    vdos_f_min_cm1=None,
    vdos_f_max_cm1=None,
    temperatures_k=(100.0, 300.0),
):
    """All-electron NAO-AE DFPT phonons, real-space IFCs, dispersion, and VDOS."""
    result = _ensure_run(calculation)
    req = _nao_ae_request(result)
    q_list = [] if q_path is None else [[float(x) for x in q] for q in q_path]
    raw = _native.nao_ae_crystal_dfpt_phonons(
        calculation.context,
        q_mesh=[int(n) for n in q_mesh],
        q_path=q_list,
        dfpt_tolerance=float(dfpt_tolerance),
        dfpt_max_iterations=int(dfpt_max_iterations),
        impose_asr=bool(impose_asr),
        masses_amu=None if masses_amu is None else [float(m) for m in masses_amu],
        compute_vdos=bool(compute_vdos),
        vdos_q_mesh=[int(n) for n in vdos_q_mesh],
        vdos_method=str(vdos_method),
        vdos_width_cm1=float(vdos_width_cm1),
        vdos_n_points=int(vdos_n_points),
        vdos_f_min_cm1=float("nan" if vdos_f_min_cm1 is None else vdos_f_min_cm1),
        vdos_f_max_cm1=float("nan" if vdos_f_max_cm1 is None else vdos_f_max_cm1),
        temperatures_k=[float(t) for t in temperatures_k],
        **req,
    )
    out = DfptPhononResult.from_native(raw)
    from .reporting import write_property_block

    fields = {
        "q_mesh": "x".join(str(x) for x in out.q_mesh),
        "q_points": len(out.q_points),
        "all_converged": all(q["all_converged"] for q in out.q_points),
    }
    if out.vdos is not None:
        fields["debye_temperature_K"] = f"{out.vdos.debye_temperature_k:.2f}"
    write_property_block(calculation, "[DFPT PHONONS]", fields)
    return out


def vdos(
    calculation,
    *,
    source="dfpt",
    q_mesh=(2, 2, 2),
    supercell=(2, 2, 2),
    supercell_kmesh=(1, 1, 1),
    displacement=0.02,
    vdos_q_mesh=(8, 8, 8),
    method="gaussian",
    width_cm1=10.0,
    n_points=400,
    f_min_cm1=None,
    f_max_cm1=None,
    temperatures_k=(100.0, 300.0),
    impose_asr=True,
    masses_amu=None,
    dfpt_tolerance=1e-7,
    dfpt_max_iterations=80,
):
    """Vibrational Density of States (VDOS) and harmonic thermodynamics via DFPT or finite differences."""
    result = _ensure_run(calculation)
    req = _nao_ae_request(result)
    raw = _native.nao_ae_crystal_vdos(
        calculation.context,
        source=str(source),
        q_mesh=[int(n) for n in q_mesh],
        supercell=[int(n) for n in supercell],
        supercell_kmesh=[int(n) for n in supercell_kmesh],
        displacement=float(displacement),
        vdos_q_mesh=[int(n) for n in vdos_q_mesh],
        method=str(method),
        width_cm1=float(width_cm1),
        n_points=int(n_points),
        f_min_cm1=float("nan" if f_min_cm1 is None else f_min_cm1),
        f_max_cm1=float("nan" if f_max_cm1 is None else f_max_cm1),
        temperatures_k=[float(t) for t in temperatures_k],
        impose_asr=bool(impose_asr),
        masses_amu=None if masses_amu is None else [float(m) for m in masses_amu],
        dfpt_tolerance=float(dfpt_tolerance),
        dfpt_max_iterations=int(dfpt_max_iterations),
        **req,
    )
    out = VdosResult.from_native(raw)
    from .reporting import write_property_block

    write_property_block(calculation, "[VDOS]", {
        "source": str(source),
        "method": out.method,
        "vdos_q_mesh": "x".join(str(x) for x in out.q_mesh),
        "debye_temperature_K": f"{out.debye_temperature_k:.2f}",
        "max_frequency_cm1": f"{out.max_frequency_cm1:.2f}",
    })
    return out


def superconductivity(
    calculation,
    *,
    q_mesh=(2, 2, 2),
    q_path=None,
    vdos_q_mesh=(8, 8, 8),
    vdos_method="gaussian",
    vdos_width_cm1=10.0,
    dfpt_tolerance=1e-6,
    dfpt_max_iterations=80,
    impose_asr=True,
    masses_amu=None,
    elec_smearing_ev=0.25,
    phonon_smearing_mev=1.5,
    min_phonon_mev=0.5,
    n_freq=400,
    mu_star=0.10,
    cutoff_factor=10.0,
    max_matsubara=512,
    eliashberg_tolerance=1e-6,
    eliashberg_max_iterations=300,
    n_temp_points=12,
    compute_real_axis=True,
    real_axis_points=200,
    real_axis_broadening_mev=0.02,
    fermi_velocity_ang_fs=None,
    fermi_bandwidth_ev=None,
):
    """First-principles NAO-AE DFPT EPC, Migdal-Eliashberg, and BCS superconductivity."""
    result = _ensure_run(calculation)
    req = _nao_ae_request(result)
    q_list = [] if q_path is None else [[float(x) for x in q] for q in q_path]
    raw = _native.nao_ae_crystal_superconductivity(
        calculation.context,
        q_mesh=[int(n) for n in q_mesh],
        q_path=q_list,
        vdos_q_mesh=[int(n) for n in vdos_q_mesh],
        vdos_method=str(vdos_method),
        vdos_width_cm1=float(vdos_width_cm1),
        dfpt_tolerance=float(dfpt_tolerance),
        dfpt_max_iterations=int(dfpt_max_iterations),
        impose_asr=bool(impose_asr),
        masses_amu=None if masses_amu is None else [float(m) for m in masses_amu],
        elec_smearing_ev=float(elec_smearing_ev),
        phonon_smearing_mev=float(phonon_smearing_mev),
        min_phonon_mev=float(min_phonon_mev),
        n_freq=int(n_freq),
        mu_star=float(mu_star),
        cutoff_factor=float(cutoff_factor),
        max_matsubara=int(max_matsubara),
        eliashberg_tolerance=float(eliashberg_tolerance),
        eliashberg_max_iterations=int(eliashberg_max_iterations),
        n_temp_points=int(n_temp_points),
        compute_real_axis=bool(compute_real_axis),
        real_axis_points=int(real_axis_points),
        real_axis_broadening_mev=float(real_axis_broadening_mev),
        fermi_velocity_ang_fs=None if fermi_velocity_ang_fs is None else float(fermi_velocity_ang_fs),
        fermi_bandwidth_ev=None if fermi_bandwidth_ev is None else float(fermi_bandwidth_ev),
        **req,
    )
    out = SuperconductivityResult.from_native(raw)
    from .reporting import write_property_block

    write_property_block(calculation, "[SUPERCONDUCTIVITY]", {
        "lambda": f"{out.lambda_ep:.4f}",
        "omega_log_K": f"{out.spectrum['omega_log_k']:.2f}",
        "Tc_Eliashberg_K": f"{out.tc_eliashberg_k:.3f}",
        "Tc_Allen_Dynes_K": f"{out.tc_allen_dynes_k:.3f}",
        "Tc_BCS_ren_K": f"{out.tc_bcs_k:.3f}",
        "Delta0_meV": f"{out.delta_0_mev:.4f}",
    })
    return out


def solve_eliashberg(
    frequencies_mev,
    a2f,
    *,
    dos_ef_per_spin_ev=1.0,
    mu_star=0.10,
    cutoff_factor=10.0,
    max_matsubara=512,
    tolerance=1e-6,
    max_iterations=300,
    n_temp_points=12,
    compute_real_axis=True,
    real_axis_points=200,
    real_axis_broadening_mev=0.02,
    debye_temperature_k=None,
    cell_volume_bohr3=None,
    fermi_velocity_ang_fs=None,
    fermi_bandwidth_ev=None, precision="float64",
) -> SuperconductivityResult:
    """Solve isotropic Migdal-Eliashberg + McMillan/Allen-Dynes + BCS directly from ``alpha^2 F(omega)``."""
    raw = _native.solve_eliashberg_a2f(
        [float(w) for w in frequencies_mev],
        [float(v) for v in a2f],
        dos_ef_per_spin_ev=float(dos_ef_per_spin_ev),
        mu_star=float(mu_star),
        cutoff_factor=float(cutoff_factor),
        max_matsubara=int(max_matsubara),
        tolerance=float(tolerance),
        max_iterations=int(max_iterations),
        n_temp_points=int(n_temp_points),
        compute_real_axis=bool(compute_real_axis),
        real_axis_points=int(real_axis_points),
        real_axis_broadening_mev=float(real_axis_broadening_mev),
        debye_temperature_k=None if debye_temperature_k is None else float(debye_temperature_k),
        cell_volume_bohr3=None if cell_volume_bohr3 is None else float(cell_volume_bohr3),
        fermi_velocity_ang_fs=None if fermi_velocity_ang_fs is None else float(fermi_velocity_ang_fs),
        fermi_bandwidth_ev=None if fermi_bandwidth_ev is None else float(fermi_bandwidth_ev), precision=precision,
    )
    return SuperconductivityResult.from_native(raw)


def approximate_bcs(
    dos_ef_per_spin_ev: float,
    lambda_ep: float,
    mu_star: float,
    debye_temperature_k: float,
    *,
    cell_volume_bohr3=None,
    fermi_velocity_ang_fs=None,
    fermi_bandwidth_ev=None, precision="float64",
) -> dict:
    """Approximate BCS superconductivity parameters from first-principles DFT/DFPT quantities."""
    return _native.approximate_bcs_parameters(
        float(dos_ef_per_spin_ev),
        float(lambda_ep),
        float(mu_star),
        float(debye_temperature_k),
        cell_volume_bohr3=None if cell_volume_bohr3 is None else float(cell_volume_bohr3),
        fermi_velocity_ang_fs=None if fermi_velocity_ang_fs is None else float(fermi_velocity_ang_fs),
        fermi_bandwidth_ev=None if fermi_bandwidth_ev is None else float(fermi_bandwidth_ev), precision=precision,
    )
