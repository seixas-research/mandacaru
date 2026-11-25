# -*- coding: utf-8 -*-
# file: test/pseudopotentials/test_confinement.py

# This code is part of Mandacaru.
# MIT License
#
# Copyright (c) 2026 Leandro Seixas Rocha <leandro.rocha@ilum.cnpem.br>

"""The confined orbitals of ``pseudopotentials/confinement.py``, solved in Rust.

The confining potential and the quasi-Gaussian are checked on fixed grids against their
defining properties; the confined orbitals of the shipped ``lda-sr`` datasets against the
energy shift they were asked for (the confinement radius is chosen so that the confined level
sits that many eV above the free one), and the refusals of the native routines by name.
"""

import numpy as np
import pytest

from mandacaru.pseudopotentials import get_paw
from mandacaru.pseudopotentials.confinement import (
    confined_energy, confined_orbital, confinement_potential,
    confinement_radius, free_energy, quasi_gaussian)
from mandacaru.units import HARTREE_TO_EV
from .recipe_view import gaussian_shell

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")


def _library_present() -> bool:
    try:
        get_paw("H")
    except (FileNotFoundError, ValueError):
        return False
    return True


needs_library = pytest.mark.skipif(not _library_present(),
                                   reason="MANDACARU_PAW_PATH is not configured")


class TestFixedGrids:
    @pytest.mark.parametrize("r_c, amplitude, inner", [(6.0, 12.0, 0.6), (4.5, 5.0, 0.8)])
    def test_the_confining_potential_is_a_flat_floor_a_smooth_rise_and_a_wall(
            self, r_c, amplitude, inner):
        r = np.linspace(0.0, 8.0, 801)
        value = confinement_potential(r, r_c, amplitude, inner)
        assert np.all(value[r <= inner * r_c] == 0.0)
        assert np.all(np.isinf(value[r >= r_c]))
        rise = value[(r > inner * r_c) & (r < r_c)]
        assert np.all(rise >= 0.0) and np.all(np.isfinite(rise))
        assert np.all(np.diff(rise) >= 0.0)

    def test_the_quasi_gaussian_vanishes_with_its_slope_at_the_cutoff(self):
        r = np.linspace(0.0, 8.0, 80001)
        values = quasi_gaussian(r, 0.5, 6.0)
        edge = np.flatnonzero(r < 6.0)[-1]
        assert abs(values[edge]) < 1e-8
        assert abs((values[edge] - values[edge - 1]) / (r[1] - r[0])) < 1e-3
        assert np.all(values[r >= 6.0] == 0.0)


@needs_library
class TestConfinedOrbitals:
    @pytest.mark.parametrize("symbol, l", [("H", 0), ("O", 0), ("O", 1), ("Si", 1), ("Cu", 2)])
    @pytest.mark.parametrize("shift", [0.1, 0.3])
    def test_the_radius_puts_the_level_the_requested_shift_above_the_free_one(
            self, symbol, l, shift):
        pp = get_paw(symbol)
        orbital = confined_orbital(pp, l, shift)
        assert orbital.free_energy == pytest.approx(free_energy(pp, l), abs=1e-12)
        assert orbital.achieved_shift == pytest.approx(shift, abs=1e-4)
        assert (orbital.energy - orbital.free_energy) * HARTREE_TO_EV == pytest.approx(
            shift, abs=1e-4)
        assert orbital.energy == pytest.approx(
            confined_energy(pp, l, orbital.r_c), abs=1e-9)
        assert orbital.radial[pp.r >= orbital.r_c].max(initial=0) == 0

    def test_a_looser_shift_gives_a_larger_radius(self):
        pp = get_paw("O")
        assert confinement_radius(pp, 0, 0.05) > confinement_radius(pp, 0, 0.3)

    def test_a_shift_beyond_the_sphere_takes_the_tightest_wall(self):
        pp = get_paw("O")
        radius = confinement_radius(pp, 0, 5.0, tightest=True)
        assert radius == pytest.approx(pp.channels[0].r_cut / 0.6, rel=1e-12)
        orbital = confined_orbital(pp, 0, 5.0)
        assert orbital.r_c == pytest.approx(radius, rel=1e-12)
        assert 0.0 < orbital.achieved_shift < 5.0

    def test_a_shift_too_large_is_refused_with_the_largest_usable(self):
        with pytest.raises(ValueError, match="the largest usable value is about"):
            confinement_radius(get_paw("O"), 0, 5.0)

    @pytest.mark.parametrize("symbol", ["H", "O", "Si", "Cu"])
    @pytest.mark.parametrize("shift", [0.1, 0.05])
    def test_the_gaussian_polarization_shell_is_normalized(self, symbol, shift):
        shell = gaussian_shell(get_paw(symbol), shift)
        table = get_paw(symbol).r
        assert np.trapezoid(shell.radial ** 2 * table ** 2,
                            table) == pytest.approx(1.0, abs=1e-12)


@needs_library
class TestTheNativeRoutinesRefuse:
    def test_a_wall_outside_the_table(self):
        with pytest.raises(ValueError, match="radial table"):
            confined_energy(get_paw("H"), 0, 31.0)

    def test_a_bad_confining_potential(self):
        with pytest.raises(ValueError, match="confining potential"):
            confined_energy(get_paw("H"), 0, 6.0, amplitude=-1.0)
        with pytest.raises(ValueError, match="confining potential"):
            confined_energy(get_paw("H"), 0, 6.0, inner_fraction=1.0)

    def test_a_missing_channel(self):
        with pytest.raises(KeyError):
            confined_energy(get_paw("H"), 5, 6.0)

    def test_a_nonpositive_shift(self):
        with pytest.raises(ValueError, match="energy_shift"):
            confinement_radius(get_paw("H"), 0, 0.0)
