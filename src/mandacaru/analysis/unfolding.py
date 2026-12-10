"""Electronic structure post-processing views: fatbands, band unfolding, and unfolded spectral functions."""

from __future__ import annotations

import json
import numpy as np


class Fatbands:
    """Projected band structure (fatbands) along an ASE ``BandPath``."""

    def __init__(self, bandpath, energies, weights, orbitals, fermi_level, spin_texture=None):
        self.bandpath = bandpath
        self.energies = energies
        self.weights = weights
        self.orbitals = orbitals
        self.fermi_level = float(fermi_level)
        self.spin_texture = spin_texture

    def project(self, *, species=None, atoms=None, l=None, orbital=None, spin=None):
        """Sum projected orbital weights matching the requested selectors."""
        l_map = {"s": 0, "p": 1, "d": 2, "f": 3}
        if isinstance(l, str):
            l = l_map[l.lower()]
        sp_set = {species} if isinstance(species, str) else (set(species) if species is not None else None)
        at_set = {atoms} if isinstance(atoms, int) else (set(atoms) if atoms is not None else None)
        orb_set = {orbital} if isinstance(orbital, str) else (set(orbital) if orbital is not None else None)
        mask = np.array([
            (sp_set is None or o["species"] in sp_set)
            and (at_set is None or o["atom"] in at_set)
            and (l is None or o["l"] == l)
            and (orb_set is None or o["label"] in orb_set)
            for o in self.orbitals
        ], dtype=bool)
        if not np.any(mask):
            return np.zeros(self.energies.shape if spin is None else self.energies.shape[1:], dtype=float)
        summed = self.weights[..., mask].sum(axis=-1)
        return summed if spin is None else summed[int(spin)]

    def save_npz(self, path):
        x, sp_x, labels = self.bandpath.get_linear_kpoint_axis()
        np.savez(
            path,
            k_distances=x,
            special_distances=sp_x,
            special_labels=np.array(labels),
            kpoints=self.bandpath.kpts,
            energies=self.energies,
            weights=self.weights,
            fermi_level=self.fermi_level,
            spin_texture=np.empty(0) if self.spin_texture is None else self.spin_texture,
        )

    def to_json(self, path):
        x, sp_x, labels = self.bandpath.get_linear_kpoint_axis()
        payload = {
            "k_distances": x.tolist(),
            "special_distances": sp_x.tolist(),
            "special_labels": list(labels),
            "fermi_level": self.fermi_level,
            "orbitals": self.orbitals,
            "energies": self.energies.tolist(),
            "weights": self.weights.tolist(),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)


class BandUnfolding:
    """Supercell band unfolding onto a primitive-cell ASE ``BandPath``."""

    def __init__(self, bandpath, energies, weights, supercell_matrix, multiplicity, n_unique_k_sc, fermi_level, raw):
        self.bandpath = bandpath
        self.energies = energies
        self.weights = weights
        self.supercell_matrix = supercell_matrix
        self.multiplicity = int(multiplicity)
        self.n_unique_k_sc = int(n_unique_k_sc)
        self.fermi_level = float(fermi_level)
        self._raw = raw

    def save_npz(self, path):
        x, sp_x, labels = self.bandpath.get_linear_kpoint_axis()
        np.savez(
            path,
            k_distances=x,
            special_distances=sp_x,
            special_labels=np.array(labels),
            kpoints=self.bandpath.kpts,
            energies=self.energies,
            weights=self.weights,
            supercell_matrix=self.supercell_matrix,
            multiplicity=self.multiplicity,
            fermi_level=self.fermi_level,
        )


class UnfoldedSpectralFunction:
    """Unfolded spectral function A(k, E) along a primitive-cell ASE ``BandPath``."""

    def __init__(self, bandpath, energies, values, sum_rule, fermi_level):
        self.bandpath = bandpath
        self.energies = energies
        self.values = values
        self.sum_rule = sum_rule
        self.fermi_level = float(fermi_level)

    def save_npz(self, path):
        x, sp_x, labels = self.bandpath.get_linear_kpoint_axis()
        np.savez(
            path,
            k_distances=x,
            special_distances=sp_x,
            special_labels=np.array(labels),
            energies=self.energies,
            values=self.values,
            sum_rule=self.sum_rule,
            fermi_level=self.fermi_level,
        )


def _ase_bandpath(cell, pbc, path, npoints):
    from ase.dft.kpoints import BandPath
    from .. import _native
    from ..integrations import kspace as _kspace

    text, points = _kspace.path_arguments(path)
    raw = _native.ase_band_path(np.ascontiguousarray(cell, dtype=float), [bool(p) for p in pbc], int(npoints), text, points)
    return BandPath(cell, kpts=raw["kpoints"], special_points=raw["special_points"], path=raw["path"])


def compute_fatbands(calc, path=None, npoints=100):
    from .. import _native

    calc._periodic_snapshot()
    atoms = calc.atoms
    bp = _ase_bandpath(atoms.cell.array, atoms.pbc, path, npoints)
    raw = calc.result.periodic.fatbands_at(bp.kpts.tolist())
    orbitals = [
        {"atom": int(a), "species": s, "l": int(l), "label": lbl}
        for a, s, l, lbl in zip(raw["orbital_atoms"], raw["orbital_species"], raw["orbital_ls"], raw["orbital_labels"])
    ]
    energies = _native.to_user_units(np.ascontiguousarray(raw["eigenvalues"], dtype=float), "energy")
    return Fatbands(bp, energies, np.asarray(raw["weights"], dtype=float), orbitals, calc.get_fermi_level(), raw["spin_texture"])


def compute_band_unfolding(calc, primitive_atoms=None, path=None, npoints=100, supercell_matrix=None, tol=1e-4):
    from .. import _native

    calc._periodic_snapshot()
    atoms = calc.atoms
    prim = primitive_atoms if primitive_atoms is not None else atoms
    bp = _ase_bandpath(prim.cell.array, prim.pbc, path, npoints)
    prim_bohr = None if supercell_matrix is not None else (_native.length_to_bohr(np.ascontiguousarray(prim.cell.array, dtype=float), "A")).tolist()
    m_arg = None if supercell_matrix is None else np.asarray(supercell_matrix, dtype=int).tolist()
    raw = calc.result.periodic.unfold_bands(bp.kpts.tolist(), supercell_matrix=m_arg, primitive_cell_bohr=prim_bohr, tol=float(tol))
    energies = _native.to_user_units(np.ascontiguousarray(raw["eigenvalues"], dtype=float), "energy")
    return BandUnfolding(bp, energies, np.asarray(raw["weights"], dtype=float), np.asarray(raw["supercell_matrix"], dtype=int), raw["multiplicity"], raw["n_unique_k_sc"], calc.get_fermi_level(), raw)


def compute_unfolded_spectral_function(calc, unfolding, energies, eta=0.1, broadening="gaussian", projection_weights=None):
    from .. import _native

    raw = unfolding._raw
    e_ha = _native.energy_to_hartree(np.ascontiguousarray(energies, dtype=float), "eV").tolist()
    eta_ha = float(_native.energy_to_hartree(float(eta), "eV"))
    proj = None if projection_weights is None else np.asarray(projection_weights, dtype=float).ravel().tolist()
    sf = calc.result.periodic.spectral_function_from_unfolded(
        np.asarray(raw["eigenvalues"], dtype=float).ravel().tolist(),
        np.asarray(raw["weights"], dtype=float).ravel().tolist(),
        int(raw["spins"]), int(raw["n_k_pc"]), int(raw["n_bands"]),
        e_ha, eta_ha, broadening=broadening, projection_weights=proj,
    )
    vals_ev = _native.energy_to_hartree(np.ascontiguousarray(sf["values"], dtype=float), "eV")
    return UnfoldedSpectralFunction(unfolding.bandpath, np.asarray(energies, dtype=float), vals_ev, np.asarray(sf["sum_rule"], dtype=float), unfolding.fermi_level)


def interpolate_spectral(calc, coarse_k_pc, coarse_sf, target_bandpath, sigma_k=0.15):
    from .. import _native

    e_ha = _native.energy_to_hartree(np.ascontiguousarray(coarse_sf.energies, dtype=float), "eV").tolist()
    vals_ha = _native.to_user_units(np.ascontiguousarray(coarse_sf.values, dtype=float), "energy")
    spins = int(coarse_sf.values.shape[0])
    out = calc.result.periodic.interpolate_unfolded_spectral(
        np.asarray(coarse_k_pc, dtype=float).tolist(),
        vals_ha.ravel().tolist(),
        np.asarray(coarse_sf.sum_rule, dtype=float).ravel().tolist(),
        e_ha, spins, target_bandpath.kpts.tolist(), float(sigma_k),
    )
    vals_ev = _native.energy_to_hartree(np.ascontiguousarray(out["values"], dtype=float), "eV")
    return UnfoldedSpectralFunction(target_bandpath, coarse_sf.energies, vals_ev, np.asarray(out["sum_rule"], dtype=float), coarse_sf.fermi_level)
