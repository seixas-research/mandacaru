"""Matplotlib plotting helpers for STM images, IR/Raman spectra, VDOS, and superconductivity."""

from __future__ import annotations

from pathlib import Path


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def plot_stm(stm, path=None, *, cmap="afmhot", title=None, dpi=150):
    """Render a 2D :class:`~mandacaru.analysis.properties.StmImage` using Matplotlib.

    Returns ``(fig, ax)``, optionally saving to ``path``.
    """
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    mesh = ax.pcolormesh(stm.x_ang, stm.y_ang, stm.image, shading="auto", cmap=cmap)
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    label = f"Height ({stm.image_units})" if stm.mode == "constant_current" else f"LDOS ({stm.image_units})"
    fig.colorbar(mesh, ax=ax, label=label)
    ax.set_title(title or f"STM ({stm.mode}, V_bias = {stm.bias_v:+.2f} V)")
    fig.tight_layout()
    if path is not None:
        fig.savefig(Path(path), dpi=dpi)
    return fig, ax


def plot_vibrational_spectrum(wavenumbers_cm1, intensity, path=None, *, ylabel="Intensity", title=None, dpi=150):
    """Plot a broadened IR or Raman vibrational spectrum vs. wavenumber (cm^-1)."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(wavenumbers_cm1, intensity, linewidth=1.6)
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    if path is not None:
        fig.savefig(Path(path), dpi=dpi)
    return fig, ax


def plot_vdos(vdos, path=None, *, projected=True, title=None, dpi=150):
    """Plot total (and optionally atom-projected) Vibrational Density of States."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(vdos.frequencies_cm1, vdos.total_dos, color="black", linewidth=1.8, label="Total VDOS")
    if projected:
        for idx, curve in enumerate(vdos.projected_dos):
            ax.plot(vdos.frequencies_cm1, curve, linewidth=1.1, alpha=0.8, label=f"Atom {idx}")
    ax.set_xlabel("Frequency (cm⁻¹)")
    ax.set_ylabel("VDOS (states / cm⁻¹ / cell)")
    ax.set_title(title or f"VDOS ({vdos.method}, Θ_D = {vdos.debye_temperature_k:.1f} K)")
    ax.legend(frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(Path(path), dpi=dpi)
    return fig, ax


def plot_a2f(sc, path=None, *, title=None, dpi=150):
    """Plot Eliashberg spectral function alpha^2 F(omega) and cumulative lambda(omega)."""
    plt = _pyplot()
    fig, ax1 = plt.subplots(figsize=(6.8, 4.2))
    w = sc.spectrum["frequencies_mev"]
    ax1.fill_between(w, sc.spectrum["a2f"], alpha=0.25, color="tab:blue")
    ax1.plot(w, sc.spectrum["a2f"], color="tab:blue", linewidth=1.6, label="α²F(ω)")
    ax1.set_xlabel("Phonon Energy ω (meV)")
    ax1.set_ylabel("α²F(ω)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(w, sc.spectrum["cumulative_lambda"], color="tab:red", linewidth=1.6, linestyle="--", label="λ(ω)")
    ax2.set_ylabel("Cumulative λ(ω)", color="tab:red")
    ax1.set_title(title or f"Eliashberg α²F(ω) (λ = {sc.lambda_ep:.3f}, T_c = {sc.tc_eliashberg_k:.2f} K)")
    fig.tight_layout()
    if path is not None:
        fig.savefig(Path(path), dpi=dpi)
    return fig, (ax1, ax2)


def plot_eliashberg_gap(sc, path=None, *, title=None, dpi=150):
    """Plot superconducting gap Delta(T) and (when available) real-axis tunneling DOS N_s(omega)/N(E_F)."""
    plt = _pyplot()
    ra = sc.eliashberg.get("real_axis")
    if ra is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        ax1.plot(sc.eliashberg["gap_vs_temp_k"], sc.eliashberg["gap_vs_temp_mev"], "o-", linewidth=1.6)
        ax1.set_xlabel("Temperature T (K)")
        ax1.set_ylabel("Gap Δ(T) (meV)")
        ax1.set_title(title or f"Migdal-Eliashberg Gap (T_c = {sc.tc_eliashberg_k:.2f} K)")
        ax2.plot(ra["energies_mev"], ra["tunneling_dos"], linewidth=1.6, color="tab:purple")
        ax2.set_xlabel("Quasiparticle Energy ω (meV)")
        ax2.set_ylabel("N_s(ω) / N(E_F)")
        ax2.set_title(f"Tunneling DOS (Δ_edge = {ra['gap_edge_mev']:.3f} meV)")
        fig.tight_layout()
        if path is not None:
            fig.savefig(Path(path), dpi=dpi)
        return fig, (ax1, ax2)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(sc.eliashberg["gap_vs_temp_k"], sc.eliashberg["gap_vs_temp_mev"], "o-", linewidth=1.6)
    ax.set_xlabel("Temperature T (K)")
    ax.set_ylabel("Gap Δ(T) (meV)")
    ax.set_title(title or f"Migdal-Eliashberg Gap (T_c = {sc.tc_eliashberg_k:.2f} K)")
    fig.tight_layout()
    if path is not None:
        fig.savefig(Path(path), dpi=dpi)
    return fig, ax
