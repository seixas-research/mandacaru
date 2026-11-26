# -*- coding: utf-8 -*-
# file: test_multipoles.py

"""The PAW-LCAO compensation multipoles (:mod:`mandacaru.pseudopotentials.multipoles`).

Copper is the witness: its 3d channel is cut at 0.77 Bohr and its 4s at 2.78,
so every s-d moment integrates the d partial waves well past their own cutoff.
Until 2026-09-27 the smooth d wave there was the stored Bessel expansion, which
diverges outside ``r_cut``; the s-d moments came out ~100x too large and the
isolated copper atom collapsed to -16,000 Ha as the grid was refined.

The shape function, the Gaunt coefficients, the raw-basis transform of the moments
and the remainder beyond the multipoles are pinned in Rust (the ``multipole``,
``multipole_pairs`` and ``basis_blocks`` tests of ``mandacaru-paw``).
"""

import numpy as np
import pytest

from mandacaru.pseudopotentials import get_paw
from mandacaru.pseudopotentials.multipoles import partial_waves, radial_moments


@pytest.fixture(scope="module")
def copper():
    return get_paw("Cu")


class TestPartialWaves:
    @pytest.mark.parametrize("l", [0, 2])
    def test_the_smooth_wave_is_the_all_electron_one_beyond_its_cutoff(
            self, copper, l):
        r = np.asarray(copper.r)
        outside = r > copper.channels[l].r_cut
        ae, smooth = partial_waves(copper, l)
        for a, s in zip(ae, smooth):
            assert np.array_equal(s[outside], a[outside])

    @pytest.mark.parametrize("l", [0, 2])
    def test_they_join_continuously_at_the_cutoff(self, copper, l):
        r = np.asarray(copper.r)
        k = int(np.searchsorted(r, copper.channels[l].r_cut, side="right"))
        ae, smooth = partial_waves(copper, l)
        for a, s in zip(ae, smooth):
            assert s[k - 1] == pytest.approx(a[k - 1], abs=1e-4)


class TestCrossMoments:
    def test_the_projector_basis_transform_validates_its_shapes(self):
        from mandacaru import _native
        from mandacaru.pseudopotentials.native_context import context

        b1 = np.array([[2., 1.], [0., 1.]])
        with pytest.raises(ValueError, match="shape"):
            _native.paw_projector_basis_transform(
                context(), b1, np.eye(2).reshape(1, 4), np.eye(2), "raw")

    def test_s_d_quadrupoles_are_of_the_size_of_the_d_moments(self, copper):
        """The divergent expansion put them at 20-40; the correct ones are
        a few tenths, like the d-d moments of the same shell."""
        cross = np.abs(radial_moments(copper, 0, 2, 2)).max()
        own = np.abs(radial_moments(copper, 2, 2, 2)).max()
        assert cross < 1.0
        assert cross < 20.0 * max(own, 1e-2)
