"""Calculator hand-offs for nonlinear optical properties: periodic Second-Harmonic Generation
(``get_shg``, both ``PAW-LCAO`` and ``NAO-AE``) and molecular finite-field hyperpolarizability
(``get_hyperpolarizability``)."""

from __future__ import annotations

from .. import _native
from ..analysis.nlo import Hyperpolarizability, ShgSpectrum
from .real_time import reference


def shg(
    calculation,
    energies=None,
    damping=0.1,
    *,
    bands=None,
    scissor=0.0,
    symmetry=True,
    kpts=None,
):
    """Second-harmonic generation tensor chi^(2)(-2w; w, w) of an insulating crystal."""
    state, periodic = reference(calculation, "get_shg")
    if not periodic:
        raise ValueError("get_shg requires a periodic crystal; use get_hyperpolarizability for molecules")
    freq_arg = None if energies is None else [float(e) for e in energies]
    kpts_arg = None if kpts is None else tuple(int(n) for n in kpts)
    if state is calculation.result:
        raw = state._raw["crystal_state"].shg(
            functional=calculation.xc,
            energies=freq_arg,
            damping=float(damping),
            atomic_units=calculation._atomic_units,
            bands=bands,
            scissor=float(scissor),
            symmetry=bool(symmetry),
            kpts=kpts_arg,
        )
    else:
        raw = _native.Session.crystal_shg(
            state,
            energies=freq_arg,
            damping=float(damping),
            atomic_units=calculation._atomic_units,
            bands=bands,
            scissor=float(scissor),
            symmetry=bool(symmetry),
            kpts=kpts_arg,
        )
    view = ShgSpectrum(raw)
    from .reporting import write_record

    write_record(calculation, "[SECOND-HARMONIC GENERATION]", view)
    return view


def hyperpolarizability(
    calculation,
    *,
    field_step=0.005,
    compute_gamma=False,
    origin=(0.0, 0.0, 0.0),
    tolerance=1e-10,
    max_iterations=400,
):
    """Finite-field static molecular polarizability alpha, first hyperpolarizability beta, and optional gamma."""
    state, periodic = reference(calculation, "get_hyperpolarizability")
    if periodic:
        raise ValueError("get_hyperpolarizability requires a molecule; use get_shg for periodic crystals")
    raw = state.hyperpolarizability(
        field_step=float(field_step),
        compute_gamma=bool(compute_gamma),
        origin=[float(v) for v in origin],
        tolerance=float(tolerance),
        max_iterations=int(max_iterations),
    )
    view = Hyperpolarizability(raw)
    from .reporting import write_property_block

    write_property_block(calculation, "[HYPERPOLARIZABILITY]", {
        "alpha_iso_au": f"{view.alpha_iso_au:.6f}",
        "beta_tot_au": f"{view.beta_tot_au:.6f}",
        "beta_tot_esu_e30": f"{view.beta_tot_esu_e30:.6f}",
        "beta_parallel_au": f"{view.beta_parallel_au:.6f}",
    })
    return view
