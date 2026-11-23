# -*- coding: utf-8 -*-
# file: test/pseudopotentials/test_diffuse.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The ``diffuse`` option of a PAW-LCAO / UPAW-LCAO basis.

``basis={"name": "PAW-LCAO", "diffuse": True}`` appends quasi-Gaussian shells,
sized from the free atom and cut at a tail norm, to each atom's ordinary
basis.  These tests pin the option's spellings, the radial function, the
one-center Gram-Schmidt, the shell counts per element, the default recipe and
the molecule path (ghosts, the box warning, the per-element form).
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from mandacaru import Mandacaru
from mandacaru.pseudopotentials import get_paw
from mandacaru.units import to_bohr
from mandacaru.pseudopotentials.diffuse import (
    DEFAULT_CUTOFF_NORM, DEFAULT_DIFFUSE, DEFAULT_RMS_RATIO,
    DEFAULT_SHELL_RATIO, LINEAR_DEPENDENCE_TOL, DiffuseRecipe,
    box_table, diffuse_label, diffuse_of, diffuse_parameters,
    diffuse_radial, refuse_crystal, validate_diffuse)
from .recipe_view import free_valence_rms
from mandacaru.pseudopotentials.orbitals import pseudo_basis

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

REFERENCE = Path(__file__).resolve().parents[1] / "migration" / "reference" / "paw"
META = json.loads((REFERENCE / "diffuse.json").read_text())
FROZEN = np.load(REFERENCE / "diffuse.npz")


def close(value, expected, tol=1e-9):
    """Largest difference relative to the largest entry of ``expected``."""
    value, expected = np.asarray(value, float), np.asarray(expected, float)
    assert value.shape == expected.shape
    scale = max(float(np.abs(expected[np.isfinite(expected)]).max(initial=0)),
                1e-300)
    assert float(np.nanmax(np.abs(value - expected), initial=0)) <= tol * scale


def strided(array):
    return array[::-(-len(array) // META["max_points"])]


def _library_present() -> bool:
    try:
        get_paw("H")
    except (FileNotFoundError, ValueError):
        return False
    return True


needs_library = pytest.mark.skipif(not _library_present(),
                                   reason="MANDACARU_PAW_PATH is not configured")


class TestOption:
    @pytest.mark.parametrize("spec", [None, False, 0, {"H": False}])
    def test_off_spellings(self, spec):
        assert validate_diffuse(spec) is None
        assert diffuse_label(spec) == "no diffuse"

    def test_true_is_the_default_recipe(self):
        assert validate_diffuse(True) is DEFAULT_DIFFUSE
        assert validate_diffuse({}) == DEFAULT_DIFFUSE

    def test_an_int_is_the_count(self):
        assert validate_diffuse(2) == DiffuseRecipe(count=2)

    @pytest.mark.parametrize("shells, expected", [
        ("present", "present"), ("sp", (0, 1)), (["s", "p"], (0, 1)),
        ([1, 0], (0, 1)), ("spdf", (0, 1, 2, 3)), (["d"], (2,))])
    def test_shell_spellings(self, shells, expected):
        assert validate_diffuse({"shells": shells}).shells == expected

    def test_a_recipe_dict(self):
        recipe = validate_diffuse({"shells": "sp", "count": 2,
                                   "rms_ratio": 2.4, "ratio": 2.0,
                                   "cutoff_norm": 1e-6})
        assert recipe == DiffuseRecipe(shells=(0, 1), count=2, rms_ratio=2.4,
                                       ratio=2.0, cutoff_norm=1e-6)
        assert validate_diffuse(recipe) is recipe          # idempotent

    def test_an_element_mapping(self):
        table = validate_diffuse({"h": True, "O": {"shells": "p"},
                                  "*": False})
        assert table == {"H": DEFAULT_DIFFUSE,
                         "O": DiffuseRecipe(shells=(1,)), "*": None}
        assert diffuse_of(table, "H") is DEFAULT_DIFFUSE
        assert diffuse_of(table, "C") is None
        assert diffuse_of({"*": 1}, "C") == DEFAULT_DIFFUSE

    @pytest.mark.parametrize("spec, match", [
        ({"radius_scale": 2.0}, "unknown diffuse key"),
        ({"shells": "sx"}, "shells"),
        ({"shells": [5]}, "shells"),
        ({"rms_ratio": 1.0}, "rms_ratio"),
        ({"ratio": 0.5}, "ratio"),
        ({"count": 0}, "count"),
        ({"count": True}, "count"),
        ({"rms_radius": -1.0}, "rms_radius"),
        ({"cutoff_norm": 0.1}, "cutoff_norm"),
        ({"H": True, "count": 2}, "not a mix"),
        ({"H": {"O": True}}, "cannot nest"),
        (-1, "count"),
        ("yes", "diffuse must be")])
    def test_refusals(self, spec, match):
        with pytest.raises(ValueError, match=match):
            validate_diffuse(spec)

    def test_a_crystal_is_refused(self):
        refuse_crystal(None)
        with pytest.raises(ValueError, match="molecules"):
            refuse_crystal(True)


class TestFrozenPythonOutputs:
    """The Rust radial functions against the Python ones they replace
    (``test/migration/reference/paw/diffuse.npz``, inputs in the JSON).  The
    closed forms agree to 1e-9 (measured 3e-11); the tables behind the
    Fourier filter and the projection too.

    Since 2026-11-16 the keys that read the shipped library are self-pins of the production
    routine on the regenerated library (file format 3): the ``library_refreeze`` entry of the
    JSON beside the reference lists them with the library digests and the extension; the other
    keys keep their Python-era values."""

    def test_the_width_and_the_support(self):
        for l, rms, cutoff, alpha, r_cut, cut, unit in FROZEN["parameters"]:
            got_alpha, got_cut = diffuse_parameters(int(l), rms, cutoff)
            assert got_alpha == pytest.approx(alpha, rel=1e-9)
            assert got_cut == pytest.approx(r_cut, rel=1e-9)
            # c_l = r_cut sqrt(alpha) and the unit-alpha rms are the factors.
            assert got_cut * np.sqrt(got_alpha) == pytest.approx(cut, rel=1e-9)
            assert rms * np.sqrt(got_alpha) == pytest.approx(unit, rel=1e-9)

    @pytest.mark.parametrize("l", [0, 1, 2])
    @pytest.mark.parametrize("cutoff_norm", [1e-4, 1e-6])
    def test_the_radial_function(self, l, cutoff_norm):
        values, alpha, r_cut = diffuse_radial(
            FROZEN["radial_r"], l, 4.0, cutoff_norm)
        close(values, FROZEN[f"radial_{l}_{cutoff_norm}"], 1e-10)
        close([alpha, r_cut], FROZEN[f"radial_{l}_{cutoff_norm}_ar"], 1e-10)

    @needs_library
    def test_the_free_valence_radii(self):
        for symbol, expected in META["free_valence_rms"].items():
            got = free_valence_rms(get_paw(symbol))
            assert {str(k) for k in got} == set(expected)
            for l, value in got.items():
                assert value == pytest.approx(expected[str(l)], rel=1e-9)

    @needs_library
    @pytest.mark.parametrize("case", [c for c in META["cases"]
                                      if "error" not in c],
                             ids=lambda c: c["tag"])
    def test_the_shells_and_their_tables(self, case):
        symbol = case["symbol"]
        record = {}
        functions, _owners = pseudo_basis(
            [symbol], np.zeros((1, 3)), {symbol: get_paw(symbol)},
            options={"size": "DZP", "energy_shift": 0.1, "diffuse": case["spec"]},
            filter_wavevector=case["k_c"], report=record)
        assert len(functions) == case["n_functions"]
        shells = record["diffuse"].get(symbol, [])
        assert len(shells) == len(case["shells"])
        for got, (l, index, n, ref_l, ref_rms, rms, alpha, r_cut, residual,
                  accepted, r_max) in zip(shells, case["shells"]):
            assert (got.l, got.index, got.n, got.reference_l,
                    got.accepted) == (l, index, n, ref_l, accepted)
            for value, expected in ((got.reference_rms, ref_rms),
                                    (got.rms, rms), (got.alpha, alpha),
                                    (got.r_cut, r_cut), (got.r_max, r_max)):
                assert value == pytest.approx(expected, rel=1e-9)
            assert got.residual == pytest.approx(residual, rel=1e-8, abs=1e-12)
        tables = {}
        for f in functions:
            if f.diffuse:
                tables.setdefault(id(f.table.values), f.table)
        assert len(tables) == len(case["tables"])
        for i, (table, (n, l, length, r_end)) in enumerate(
                zip(tables.values(), case["tables"])):
            assert (table.n, table.l, len(table.r)) == (n, l, length)
            assert float(table.r[-1]) == pytest.approx(r_end, rel=1e-12)
            close(strided(table.r), FROZEN[f"{case['tag']}_{i}_r"], 1e-13)
            close(strided(table.values), FROZEN[f"{case['tag']}_{i}_v"], 1e-8)


@needs_library
class TestBoxDiagnostic:
    """The cell that cuts a diffuse tail: the engine samples every diffuse function on the grid
    (``paw::molecular::Setup::diffuse_box``) and the calculator warns and tabulates."""

    @staticmethod
    def _run(cell):
        atoms = h2(cell)
        atoms.calc = Mandacaru(method="rhf", basis={"name": "PAW-LCAO", "diffuse": True},
                               grid_spacing=0.35)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            atoms.get_potential_energy()
        cut = [w for w in caught if "the cell cuts" in str(w.message)]
        return atoms.calc._basis_report["diffuse_box"], cut

    def test_a_box_that_holds_the_tails_is_silent_and_every_ratio_is_one(self):
        box, cut = self._run(15.4)
        assert not cut and box["short"] == 0 and box["worst"] is None
        assert box["ratios"] and all(abs(ratio - 1.0) < 1e-3 for _f, _a, ratio in box["ratios"])

    def test_the_face_distance_is_the_distance_to_the_nearest_face(self):
        box, _cut = self._run(15.4)
        assert [row[0] for row in box["rows"]] == [0, 1]
        for _atom, r_cut, face, _ratio in box["rows"]:
            # The atoms sit within 0.4 A of the center of a 15.4 A cell.
            assert face == pytest.approx(to_bohr(7.7), abs=to_bohr(0.5))
            assert 0.0 < r_cut < face

    def test_a_small_box_is_cut_and_the_worst_function_is_named(self):
        box, cut = self._run(7.0)
        assert len(cut) == 1 and box["short"] > 0
        function, atom, ratio = box["worst"]
        assert ratio < 1.0 - 1e-4 and atom in (0, 1)
        assert min(r for _f, _a, r in box["ratios"]) == ratio
        assert box["ratios"][[f for f, _a, _r in box["ratios"]].index(function)][1] == atom

    def test_the_table_lists_r_cut_against_the_face(self):
        box, _cut = self._run(7.0)
        table = box_table(box, ["H", "H"])
        assert table[0][:3] == ("atom", "symbol", "r_cut_Bohr") and len(table) == 3
        assert all(row[1] == "H" and float(row[2]) > float(row[4]) for row in table[1:])


class TestTheDefaultRecipe:
    def test_the_constants(self):
        # The recipe diffuse=True selects, chosen from the measurements in
        # HISTORY.md ("Diffuse functions, Phases 1-4").  A change here is a
        # change of every diffuse calculation's basis.
        assert DEFAULT_DIFFUSE == DiffuseRecipe(
            shells="present", count=1, rms_ratio=DEFAULT_RMS_RATIO,
            ratio=DEFAULT_SHELL_RATIO, rms_radius=None,
            cutoff_norm=DEFAULT_CUTOFF_NORM)
        assert DEFAULT_RMS_RATIO == 2.5
        assert DEFAULT_CUTOFF_NORM == 1e-4
        assert DEFAULT_SHELL_RATIO == pytest.approx(np.sqrt(3.5))
        assert LINEAR_DEPENDENCE_TOL == 1e-4


class TestRadialFunction:
    @pytest.mark.parametrize("l", [0, 1, 2])
    @pytest.mark.parametrize("cutoff_norm", [1e-4, 1e-6])
    def test_shape(self, l, cutoff_norm):
        r = np.linspace(0.0, 40.0, 40001)
        values, alpha, r_cut = diffuse_radial(r, l, 4.0, cutoff_norm)
        density = values * values * r * r
        # Unit norm and the requested rms radius (the *cut* function's).
        assert np.trapezoid(density, r) == pytest.approx(1.0, abs=1e-10)
        rms = np.sqrt(np.trapezoid(density * r * r, r))
        assert rms == pytest.approx(4.0, rel=1e-3)
        # r^l at the origin.
        small = r[1:6]
        ratio = values[1:6] / small ** l
        assert np.ptp(ratio) < 1e-3 * abs(ratio[0])
        # Value and slope vanish at the cutoff, and nothing lies beyond it.
        inside = r < r_cut
        edge = np.flatnonzero(inside)[-1]
        slope = np.gradient(values, r)
        assert abs(values[edge]) < 1e-6 * np.abs(values).max()
        assert abs(slope[edge]) < 1e-4 * np.abs(slope).max()
        assert np.all(values[~inside] == 0.0)

    @pytest.mark.parametrize("l", [0, 1, 2])
    def test_the_cutoff_is_the_gaussian_tail(self, l):
        from scipy.special import gammaincc

        alpha, r_cut = diffuse_parameters(l, 3.0, 1e-5)
        assert gammaincc(l + 1.5, 2 * alpha * r_cut ** 2) == \
            pytest.approx(1e-5, rel=1e-8)
        # Width and support scale together: twice the radius, twice r_cut.
        alpha2, r_cut2 = diffuse_parameters(l, 6.0, 1e-5)
        assert r_cut2 == pytest.approx(2 * r_cut)
        assert alpha2 == pytest.approx(alpha / 4)

    def test_a_tighter_tail_is_a_shorter_support(self):
        # The cost lever: 1e-4 instead of 1e-6 shortens r_cut by about 15 %.
        _a, long = diffuse_parameters(0, 4.0, 1e-6)
        _a, short = diffuse_parameters(0, 4.0, 1e-4)
        assert 0.80 < short / long < 0.90


def _atom_basis(symbol, size="DZP", diffuse=True, k_c=None,
                energy_shift=0.1):
    pp = {symbol: get_paw(symbol)}
    record = {}
    functions, owners = pseudo_basis(
        [symbol], np.zeros((1, 3)), pp, filter_wavevector=k_c,
        options={"size": size, "energy_shift": energy_shift, "diffuse": diffuse}, report=record)
    return pp[symbol], functions, record["diffuse"].get(symbol, [])


def _radial_overlap(a, b, r):
    return float(np.trapezoid(a.radial(r) * b.radial(r) * r * r, r))


@needs_library
class TestShells:
    def test_free_atom_reference(self):
        # The scale the widths are measured in: the dataset's own free
        # valence orbitals (Bohr).  Hydrogen's 1.974 became 1.967 with the
        # 1.0 Bohr sphere (2026-10-25).
        assert free_valence_rms(get_paw("H"))[0] == pytest.approx(1.967,
                                                                  abs=2e-3)
        reference = free_valence_rms(get_paw("O"))
        assert reference[0] == pytest.approx(1.316, abs=2e-3)
        assert reference[1] == pytest.approx(1.539, abs=2e-3)
        assert set(free_valence_rms(get_paw("Li"))) == {0}

    @pytest.mark.parametrize("symbol, size, shells", [
        ("H", "SZ", [0]), ("H", "DZP", [0, 1]), ("O", "SZ", [0, 1]),
        ("O", "DZP", [0, 1, 2]), ("Li", "DZP", [0, 1]),
        ("O", "TZ2P", [0, 1, 2])])
    def test_present_shells(self, symbol, size, shells):
        _pp, plain, _r = _atom_basis(symbol, size, diffuse=False)
        _pp, functions, record = _atom_basis(symbol, size)
        assert [s.l for s in record] == shells
        assert all(s.accepted for s in record)
        added = functions[len(plain):]
        assert len(added) == sum(2 * l + 1 for l in shells)
        assert all(f.kind == "diffuse" and f.diffuse for f in added)
        assert not any(getattr(f, "diffuse", False) for f in plain)

    def test_an_l_without_a_valence_state_takes_the_outermost_scale(self):
        _pp, _f, record = _atom_basis("O", "DZP")
        by_l = {s.l: s for s in record}
        assert by_l[2].reference_l == 1                  # O d from O 2p
        assert by_l[2].rms == pytest.approx(DEFAULT_RMS_RATIO * 1.539,
                                            abs=5e-3)
        _pp, _f, record = _atom_basis("Li", "DZP")
        assert {s.l: s.reference_l for s in record} == {0: 0, 1: 0}

    def test_the_ordinary_basis_is_untouched(self):
        r = np.linspace(0.0, 20.0, 801)
        _pp, plain, _r = _atom_basis("O", "DZP", diffuse=False, k_c=6.0)
        _pp, functions, _r = _atom_basis("O", "DZP", k_c=6.0)
        for a, b in zip(plain, functions):
            np.testing.assert_array_equal(a.radial(r), b.radial(r))

    def test_off_is_byte_identical(self):
        r = np.linspace(0.0, 20.0, 801)
        for size in ("SZ", "DZP"):
            pp = {"O": get_paw("O")}
            plain, _o = pseudo_basis(
                ["O"], np.zeros((1, 3)), pp, filter_wavevector=6.0,
                options={"size": size, "energy_shift": 0.1})
            for spec in (False, None, 0):
                _pp, functions, record = _atom_basis("O", size, diffuse=spec,
                                                     k_c=6.0)
                assert record == [] and len(functions) == len(plain)
                for a, b in zip(plain, functions):
                    assert type(a) is type(b)
                    np.testing.assert_array_equal(a.radial(r), b.radial(r))

    @pytest.mark.parametrize("k_c", [None, 6.0])
    def test_one_center_gram_schmidt(self, k_c):
        r = np.linspace(0.0, 30.0, 6001)
        _pp, functions, _r = _atom_basis("O", "DZP", diffuse=2, k_c=k_c)
        for f in functions:
            if not f.diffuse:
                continue
            assert _radial_overlap(f, f, r) == pytest.approx(1.0, abs=1e-6)
            for g in functions:
                if g is not f and g.l == f.l and g.m == f.m and (
                        not g.diffuse or g.n < f.n):
                    assert abs(_radial_overlap(f, g, r)) < 1e-6

    def test_a_redundant_shell_is_rejected(self):
        # A second shell practically equal to the first leaves nothing after
        # the projection: recorded as rejected, never built.
        _pp, plain, _r = _atom_basis("H", "SZ", diffuse=False)
        _pp, functions, record = _atom_basis(
            "H", "SZ", diffuse={"count": 2, "ratio": 1.0001})
        assert [s.accepted for s in record] == [True, False]
        assert record[1].residual < LINEAR_DEPENDENCE_TOL
        assert len(functions) == len(plain) + 1

    def test_a_shell_beyond_the_table_gets_its_own_grid(self):
        # Lithium's s shell reaches past the 30-Bohr dataset table.
        pp, functions, record = _atom_basis("Li", "DZP", k_c=None,
                                            diffuse={"rms_ratio": 3.0})
        s_shell = next(s for s in record if s.l == 0)
        assert s_shell.r_cut > float(pp.r[-1])
        diffuse = next(f for f in functions if f.diffuse and f.l == 0)
        assert float(diffuse.table.r[-1]) > s_shell.r_cut
        assert abs(float(diffuse.radial(np.array([31.0]))[0])) > 1e-6

    def test_an_explicit_radius_is_angstrom(self):
        from mandacaru.units import ANGSTROM_TO_BOHR

        _pp, _f, record = _atom_basis("H", "SZ", diffuse={"rms_radius": 2.5})
        assert record[0].rms == pytest.approx(2.5 * ANGSTROM_TO_BOHR)


def h2(cell, distance=0.74):
    center = np.array([cell / 2 + 0.013, cell / 2 - 0.021, cell / 2 + 0.007])
    half = np.array([0.0, 0.0, distance / 2])
    return Atoms("H2", positions=[center - half, center + half],
                 cell=[cell] * 3)


@needs_library
class TestMolecule:
    def _calculator(self, basis, **kwargs):
        return Mandacaru(method="rhf", basis=basis, grid_spacing=0.35,
                         **kwargs)

    def test_it_lowers_the_energy_in_a_box_that_holds_it(self):
        atoms = h2(15.4)
        atoms.calc = self._calculator({"name": "PAW-LCAO"})
        plain = atoms.get_potential_energy()
        atoms = h2(15.4)
        atoms.calc = self._calculator({"name": "PAW-LCAO", "diffuse": True})
        diffuse = atoms.get_potential_energy()
        assert diffuse < plain

    def test_a_small_box_is_warned_about(self):
        atoms = h2(7.0)
        atoms.calc = self._calculator({"name": "PAW-LCAO", "diffuse": True})
        with pytest.warns(RuntimeWarning, match="the cell cuts"):
            atoms.get_potential_energy()

    def _cut_warnings(self, cell, request):
        """The texts of the cut-cell warnings that ``request(atoms)`` raises on an H2 in ``cell``."""
        atoms = h2(cell)
        atoms.calc = self._calculator({"name": "PAW-LCAO", "diffuse": True})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            request(atoms)
        return [str(w.message) for w in caught if "the cell cuts" in str(w.message)]

    def test_a_force_in_a_box_that_cuts_a_tail_warns_with_the_energys_text(self):
        energy = self._cut_warnings(7.0, lambda atoms: atoms.get_potential_energy())
        force = self._cut_warnings(7.0, lambda atoms: atoms.get_forces())
        assert len(energy) == 1 and force == energy

    def test_a_force_in_a_box_that_holds_the_tails_does_not_warn(self):
        assert self._cut_warnings(15.4, lambda atoms: atoms.get_forces()) == []

    def test_a_force_after_the_energy_in_a_cut_box_warns_again(self):
        atoms = h2(7.0)
        atoms.calc = self._calculator({"name": "PAW-LCAO", "diffuse": True})
        atoms.get_potential_energy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            atoms.get_forces()
        assert len([w for w in caught if "the cell cuts" in str(w.message)]) == 1

    def test_the_hydroxide_force_is_the_derivative_of_the_reconverged_energy(self):
        """OH- (PBE, the shipped filtered basis with diffuse shells, a tilted bond so that no force
        component vanishes by symmetry) in a box that holds the tails: the analytic force against
        a Richardson-extrapolated central difference (steps 1e-3 and 5e-4 Angstrom) of energies
        reconverged at each displaced geometry, on the calculator's frozen grid.  The raw force is
        compared because the default projection removes the rigid part of the egg box, which a
        finite difference on a fixed grid keeps.  Measured 2026-11-23: 3.6e-8 (O x) and 1.2e-9
        eV/A (H z) at 0.3 A spacing; the Rust gates reach 1e-7, so the route adds only conversions."""
        cell = 16.0
        center = np.array([cell / 2 + 0.013, cell / 2 - 0.021, cell / 2 + 0.007])
        along = np.array([1.0, 2.0, 2.0]) / 3.0
        atoms = Atoms("OH", positions=[center - 0.485 * along, center + 0.485 * along],
                      cell=[cell] * 3)
        atoms.calc = Mandacaru(
            method="dft", xc="pbe", charge=-1, basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True},
            grid_spacing=0.3, project_translation=False, scf_options={"tolerance": 1e-11})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analytic = atoms.get_forces()
        assert [w for w in caught if "the cell cuts" in str(w.message)] == []
        for atom, axis in ((0, 0), (1, 2)):
            energies = {}
            for step in (1e-3, 5e-4):
                for sign in (1, -1):
                    moved = atoms.copy()
                    moved.positions[atom, axis] += sign * step
                    moved.calc = atoms.calc
                    energies[sign * step] = moved.get_potential_energy()
            coarse, fine = (-(energies[s] - energies[-s]) / (2 * s) for s in (1e-3, 5e-4))
            richardson = fine + (fine - coarse) / 3.0
            assert abs(analytic[atom, axis]) > 0.3
            assert analytic[atom, axis] == pytest.approx(richardson, abs=5e-7)

    def test_an_energy_ranked_truncation_of_the_virtuals_is_refused(self):
        """Diffuse shells make the lowest virtual orbitals, so the 'energy' ranking would fill the
        register with them (``basis::diffuse::refuse_energy_ranking``); an MP2 ranking is allowed."""
        def run(active_space):
            atoms = h2(15.4)
            atoms.calc = Mandacaru(
                method="adapt-vqe", basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True},
                active_space=active_space, grid_spacing=0.35, pool="fermionic",
                max_iterations=1, profile=False, trace=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return atoms.get_potential_energy()

        with pytest.raises(ValueError, match="diffuse function.*ranked by 'energy'"):
            run({"orbitals": {"occupied": 1, "virtual": 2}})
        assert np.isfinite(run({"method": "mp2", "orbitals": {"occupied": 1, "virtual": 2}}))

    def test_upaw_has_it(self):
        atoms = h2(15.4)
        atoms.calc = self._calculator({"name": "UPAW-LCAO", "diffuse": True})
        plain = h2(15.4)
        plain.calc = self._calculator({"name": "UPAW-LCAO"})
        assert atoms.get_potential_energy() < plain.get_potential_energy()

    def test_a_bad_value_is_refused_by_the_constructor(self):
        with pytest.raises(ValueError, match="diffuse"):
            Mandacaru(method="rhf", basis={"name": "PAW-LCAO",
                                           "diffuse": {"width": 2}})
