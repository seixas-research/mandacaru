# -*- coding: utf-8 -*-
"""Unified active-space selector facade for RI-MP2, DLPNO-MP2, MP2, and PBET embedding."""

from __future__ import annotations

import json


class ActiveSpaceSelector(dict):
    """Unified configuration & helper for automatic active-space selection.

    Subclasses ``dict`` so instances pass directly to ``Mandacaru(active_space=selector)``
    or compose with Projection-Based Embedding via :meth:`for_embedding`. All numerical
    work (3-index RI-V/RI-LVL MP2, DLPNO-MP2 local PNOs, 1-RDM diagonalization, and
    integral transformation) executes in Rust.
    """

    def __init__(
        self,
        method: str = "ri-mp2",
        *,
        frozen="auto",
        orbitals=None,
        threshold=None,
        occ_min=None,
        occ_max=None,
        max_active_orbitals=None,
        max_qubits=None,
        ranking: str = "occupation",
        symmetry: bool | None = None,
        correlating_pairs: bool | None = None,
        pno_cutoff=None,
        t_cut_pno=None,
        pair_cutoff=None,
        t_cut_pairs=None,
        doi_cutoff=None,
        t_cut_do=None,
        localization=None,
        semicanonical: bool | None = None,
        full_domains: bool | None = None,
        amplitude_tolerance=None,
    ):
        opts = {"method": method, "ranking": ranking}
        extras = {
            "frozen": frozen,
            "orbitals": orbitals,
            "threshold": list(threshold) if isinstance(threshold, tuple) else threshold,
            "occ_min": occ_min,
            "occ_max": occ_max,
            "max_active_orbitals": max_active_orbitals,
            "max_qubits": max_qubits,
            "symmetry": symmetry,
            "correlating_pairs": correlating_pairs,
            "pno_cutoff": pno_cutoff,
            "t_cut_pno": t_cut_pno,
            "pair_cutoff": pair_cutoff,
            "t_cut_pairs": t_cut_pairs,
            "doi_cutoff": doi_cutoff,
            "t_cut_do": t_cut_do,
            "localization": localization,
            "semicanonical": semicanonical,
            "full_domains": full_domains,
            "amplitude_tolerance": amplitude_tolerance,
        }
        for key, value in extras.items():
            if value is not None:
                opts[key] = value
        super().__init__(opts)

    def to_dict(self) -> dict:
        """Return a plain JSON-serializable ``active_space`` specification dictionary."""
        return dict(self)

    def for_embedding(self, active_atoms=None, *, active_basis_functions=None, xc: str = "pbe", frozen: int = 0, **kwargs) -> dict:
        """Compose this selector with Projection-Based Embedding Theory (PBET)."""
        emb = {"xc": xc, "frozen": frozen, "active_space": self.to_dict(), **kwargs}
        if active_atoms is not None:
            emb["active_atoms"] = list(active_atoms)
        if active_basis_functions is not None:
            emb["active_basis_functions"] = list(active_basis_functions)
        return emb

    def select(self, calculator, *, representation: str = "dense", truncation=None):
        """Run active-space selection on an already-converged ``Mandacaru`` calculator."""
        return calculator.native_reference.active_model(
            json.dumps(self), representation=representation, truncation=truncation
        )
