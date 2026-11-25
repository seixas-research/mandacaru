# -*- coding: utf-8 -*-
# file: test/pseudopotentials/test_orbitals.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The valence basis of a pseudopotential: ``pseudo_basis`` and the states it is
built on (``pseudopotentials/orbitals.py``).

The radial tables are checked against closed forms (a spline of a known function, the
confinement of the table's end) and against the structure of the basis (the shells and
states the library implies), not against stored numbers.
"""

import numpy as np
import pytest

from mandacaru import _native
from mandacaru.basis.multizeta import RadialTable
from mandacaru.pseudopotentials import get_paw
from mandacaru.pseudopotentials.confinement import channel_arrays
from mandacaru.pseudopotentials.native_context import context
from mandacaru.pseudopotentials.orbitals import (
    KBProjector, PseudoAtomicOrbital, PseudoShell, _RadialTabulated, basis_states, pseudo_basis,
    valence_electrons)
from mandacaru.pseudopotentials.record import record_of

#: An empty channel's lowest level is a bound state below this (Hartree).
BOUND_LEVEL = -1e-3


# Views of the native routines these tests pin (the Python wrappers are gone): the lowest
# level and eigenstate of a channel in the dataset's own operator and the occupied states.
def _box(pp, l):
    return float(_native.paw_spectrum_box(context(), *record_of(pp), int(l)))


def _lowest_level(pp, l):
    return float(_native.pao_bound_level(context(), *channel_arrays(pp, int(l)), _box(pp, l)))


def bound_radial(pp, l):
    return _native.pao_bound_radial(context(), *channel_arrays(pp, int(l)), _box(pp, l))[0]


def occupied_states(pp):
    return [state for state in basis_states(pp) if not state.empty]

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _library_present() -> bool:
    try:
        get_paw("H")
    except (FileNotFoundError, ValueError):
        return False
    return True


needs_library = pytest.mark.skipif(not _library_present(),
                                   reason="MANDACARU_PAW_PATH is not configured")


class TestRadialTable:
    """``_RadialTabulated.radial`` and ``radial_slope`` on the table of a known function."""

    @pytest.mark.parametrize("l", [0, 1, 2])
    @pytest.mark.parametrize("start", [0.0, 0.02])
    def test_the_spline_reproduces_a_smooth_function_and_its_slope(self, l, start):
        r = start + 0.01 * np.arange(900)
        function = _RadialTabulated(r, np.exp(-r), l, 0, real=True)
        nodes = np.linspace(r[0] + 0.05, r[-1] - 0.05, 400)
        assert function.radial(nodes) == pytest.approx(np.exp(-nodes), abs=1e-8)
        assert function.radial_slope(nodes) == pytest.approx(-np.exp(-nodes), abs=1e-6)
        assert function.radial(0.37).shape == ()
        assert function.radial(0.37) == pytest.approx(np.exp(-0.37), abs=1e-8)
        assert function.radial_slope(0.37) == pytest.approx(-np.exp(-0.37), abs=1e-6)

    def test_a_shape_is_kept_for_arrays(self):
        r = np.linspace(0.1, 5.0, 60)
        function = _RadialTabulated(r, np.exp(-r), 1, 0, real=True)
        nodes = np.linspace(0.0, 6.0, 12).reshape(3, 4)
        assert function.radial(nodes).shape == (3, 4)
        assert function.radial_slope(nodes).shape == (3, 4)

    def test_a_table_that_is_not_increasing_is_refused(self):
        with pytest.raises(ValueError):
            _RadialTabulated(np.array([0.0, 1.0, 1.0, 2.0, 3.0]), np.ones(5),
                             0, 0, real=True)


@needs_library
class TestEmptyChannels:
    @pytest.mark.parametrize("symbol, l", [("Ca", 2)])
    def test_the_bound_level_and_orbital_of_an_empty_channel(self, symbol, l):
        pp = get_paw(symbol)
        level = _lowest_level(pp, l)
        assert level < BOUND_LEVEL
        assert level == pytest.approx(
            next(s.level for s in basis_states(pp) if s.l == l and s.empty), rel=1e-9)
        radial = bound_radial(pp, l)
        assert len(radial) == len(pp.r) and np.abs(radial).max() > 0.0
        # Zero past the box it was solved in.
        assert radial[-1] == 0.0


class TestShells:
    """A zeta, polarization or diffuse shell evaluated by the native table
    routines: values, slopes and the sampled kind."""

    @pytest.mark.parametrize("l", [0, 1, 2])
    @pytest.mark.parametrize("start", [0.0, 0.02])
    def test_it_samples_like_the_tabulated_orbital(self, l, start):
        r = start + 0.02 * np.arange(500)
        values = r ** l * np.exp(-r) * (1 + 0.3 * np.cos(r))
        table = RadialTable(r, values, l + 1, l, zeta=2, polarization=True)
        shell = PseudoShell(table, -l, center=[0.0, 0.0, 0.0], real=True)
        # Inside the table the shell is the interpolated function and its slope the
        # derivative of that interpolant; at the end of the table it is confined.
        nodes = np.linspace(r[0] + 0.1, r[-1] - 0.1, 300)
        expected = nodes ** l * np.exp(-nodes) * (1 + 0.3 * np.cos(nodes))
        assert shell.radial(nodes) == pytest.approx(expected, abs=1e-5)
        step = 1e-5
        numeric = (shell.radial(nodes + step) - shell.radial(nodes - step)) / (2 * step)
        assert shell.radial_slope(nodes) == pytest.approx(numeric, abs=1e-6)
        assert shell.radial(np.array([r[-1] + 1.0]))[0] == 0.0
        assert shell.r_c == float(r[-1])
        assert (shell.kind, shell.zeta, shell.state) == ("polarization", 2, (l + 1, l, -l))
        assert shell.table is table

    def test_the_kind_follows_the_table(self):
        r = np.linspace(0.01, 5.0, 200)
        kinds = {}
        for flags in ({}, {"polarization": True}, {"diffuse": True}):
            table = RadialTable(r, np.exp(-r), 1, 0, **flags)
            kinds[tuple(flags)] = PseudoShell(table, 0, real=True).kind
        assert kinds == {(): "zeta", ("polarization",): "polarization",
                         ("diffuse",): "diffuse"}

    def test_a_magnetic_number_beyond_l_is_refused(self):
        table = RadialTable(np.linspace(0.01, 5.0, 200), np.ones(200), 2, 1)
        with pytest.raises(ValueError, match=r"\|m\| <= l"):
            PseudoShell(table, 2, real=True)

    @needs_library
    def test_a_polarized_basis_is_shells_after_the_orbitals(self):
        pp = get_paw("H")
        functions, owners = pseudo_basis(
            ["H"], np.zeros((1, 3)), {"H": pp}, options={"size": "DZP"})
        kinds = [f.kind for f in functions]
        assert kinds == ["zeta"] * 2 + ["polarization"] * 3
        assert all(isinstance(f, PseudoShell) for f in functions)
        assert owners == [0] * 5


@needs_library
class TestStates:
    def test_a_semicore_channel_has_two_states(self):
        states = [(s.l, s.index, s.n, s.semicore)
                  for s in occupied_states(get_paw("Na"))]
        assert states == [(0, 0, 2, True), (0, 1, 3, False), (1, 0, 2, True)]

    def test_an_empty_channel_that_binds_joins_the_basis(self):
        states = basis_states(get_paw("Ca"))
        d = [s for s in states if s.l == 2]
        assert len(d) == 1 and d[0].empty and d[0].level < BOUND_LEVEL
        assert not any(s.empty for s in occupied_states(get_paw("Ca")))

    def test_scattering_only_channels_stay_out(self):
        assert {s.l for s in basis_states(get_paw("Li"))} == {0}

    def test_the_valence_charge(self):
        potentials = {s: get_paw(s) for s in ("H", "O")}
        assert valence_electrons(["O", "H", "H"], potentials) == \
            pytest.approx(potentials["O"].valence_charge
                          + 2 * potentials["H"].valence_charge)


@needs_library
class TestFunctions:
    def test_a_minimal_basis_keeps_the_stored_partial_wave(self):
        pp = get_paw("O")
        functions, owners = pseudo_basis(
            ["O", "O"], np.array([[0.0, 0, 0], [0, 0, 1.2]]), {"O": pp},
            options={"size": "SZ", "energy_shift": None})
        assert owners == [0] * 4 + [1] * 4
        assert all(isinstance(f, PseudoShell) for f in functions)
        np.testing.assert_array_equal(functions[0].table.values,
                                      pp.channels[0].pseudo_waves[0])

    def test_the_orbital_holds_its_arrays_and_evaluates_them(self):
        pp = get_paw("H")
        orbital = PseudoAtomicOrbital(pp, 0, 0, center=[0.0, 0.0, 0.0])
        r = np.array([0.5, 1.0, 2.0])
        np.testing.assert_allclose(
            orbital.radial(r), np.interp(r, pp.r, pp.channels[0].pseudo_waves[0]),
            rtol=1e-4)
        assert orbital.radial(np.array([pp.r[-1] + 1.0]))[0] == 0.0
        assert orbital.state == (1, 0, 0)

    def test_a_projector_carries_its_labels(self):
        pp = get_paw("O")
        projector = KBProjector(pp, 1, 0, atom_index=3, index=1,
                                radial=pp.projectors[1][1], kb_energy=0.25)
        assert projector.block_key == (3, 1, 0)
        assert projector.channel == (1, 0)
        assert projector.kb_energy == 0.25

    def test_a_size_mapping_needs_every_element(self):
        pp = get_paw("H")
        with pytest.raises(ValueError, match="no pseudo-basis size"):
            pseudo_basis(["H"], np.zeros((1, 3)), {"H": pp}, options={"size": {"O": "SZ"}})
